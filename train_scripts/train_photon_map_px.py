#!/usr/bin/env python
"""
Standalone photon-map p(x) estimator using KNN density on a surface.
Collects photons with SimpleGPUBuffer, saves the photon map each epoch,
and renders p(x) validation grids from Fibonacci camera views.
"""
import ctypes
import os
import sys
import time
from datetime import datetime
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

# Ensure repository root is on sys.path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from configs.config_namespace import parse_yaml_args
from utils.simple_gpu_buffer import SimpleGPUBuffer
from utils.utils import bounding_sphere_from_vertices, resolve_online_sample_scheme, save_exr
from utils.photon_kdtree_cache import build_kdtrees, save_kdtrees
from utils.utils_photon_px import (
    estimate_fixed_radius_auto_by_channel,
    estimate_px_batch,
)

import mitsuba as mi

try:
    from scipy.spatial import cKDTree
except ImportError as exc:
    raise RuntimeError("scipy is required for cKDTree. Install scipy to run this script.") from exc

SPHERE_RADIUS_SHELL_MULTIPLIER = 1.0 + 1e-3

log_file_handle = None


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def log_print(message):
    print(message)
    if log_file_handle:
        log_file_handle.write(f"{message}\n")
        log_file_handle.flush()


def _bytes_to_gib(value: int | float) -> float:
    return float(value) / float(1024 ** 3)


def _format_gib(value: int | float) -> str:
    return f"{_bytes_to_gib(value):.2f} GiB"


def _get_memory_snapshot() -> dict[str, int | None]:
    process_rss = None
    process_private = None
    total_phys = None
    avail_phys = None

    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi

        mem_status = _MemoryStatusEx()
        mem_status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status)):
            total_phys = int(mem_status.ullTotalPhys)
            avail_phys = int(mem_status.ullAvailPhys)

        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(_ProcessMemoryCountersEx)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            process_rss = int(counters.WorkingSetSize)
            process_private = int(counters.PrivateUsage)
    else:
        try:
            import resource

            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if sys.platform == "darwin":
                process_rss = rss_kib
            else:
                process_rss = rss_kib * 1024
        except Exception:
            process_rss = None

        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            total_phys = int(page_size * phys_pages)
            avail_phys = int(page_size * avail_pages)
        except Exception:
            total_phys = None
            avail_phys = None

    return {
        "process_rss": process_rss,
        "process_private": process_private,
        "total_phys": total_phys,
        "avail_phys": avail_phys,
    }


def _check_memory_guard(
    *,
    args,
    stage: str,
    stored_bytes: int,
    extra_headroom_bytes: int = 0,
    collected: int | None = None,
    photons_target: int | None = None,
) -> None:
    if not bool(getattr(args, "memory_guard_enabled", True)):
        return

    snapshot = _get_memory_snapshot()
    avail_phys = snapshot.get("avail_phys")
    if avail_phys is None:
        return

    min_available_gib = float(getattr(args, "memory_guard_min_available_gb", 4.0))
    min_available_bytes = int(max(min_available_gib, 0.0) * (1024 ** 3))
    required_available = int(min_available_bytes + max(int(extra_headroom_bytes), 0))
    if int(avail_phys) >= required_available:
        return

    rss = snapshot.get("process_rss")
    private = snapshot.get("process_private")
    message = [
        f"[MemoryGuard] Aborting at stage='{stage}' before the process stalls.",
        f"[MemoryGuard] Available physical RAM {_format_gib(int(avail_phys))} is below the required headroom {_format_gib(required_available)}.",
        f"[MemoryGuard] Stored photon arrays currently occupy about {_format_gib(stored_bytes)}.",
    ]
    if rss is not None:
        message.append(f"[MemoryGuard] Process working set: {_format_gib(int(rss))}.")
    if private is not None:
        message.append(f"[MemoryGuard] Process private bytes: {_format_gib(int(private))}.")
    if collected is not None and photons_target is not None:
        message.append(f"[MemoryGuard] Collected {int(collected):,} / {int(photons_target):,} photons.")
    message.append(
        "[MemoryGuard] Reduce `photon_samples_per_epoch`, reduce `online_capacity`, or lower "
        "`memory_guard_min_available_gb` if you intentionally want to run closer to the limit. "
        "Set `memory_guard_enabled=false` to disable this check."
    )
    raise MemoryError("\n".join(message))


def _fibonacci_sphere(n_samples: int):
    if int(n_samples) <= 1:
        return [[0.0, 1.0, 0.0]]
    points = []
    phi = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(int(n_samples)):
        y = 1 - (i / float(n_samples - 1)) * 2
        radius = np.sqrt(max(0.0, 1 - y * y))
        theta = phi * i
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        points.append([float(x), float(y), float(z)])
    return points

def _choose_grid_shape(num_images: int, *, target_ratio: float = 4.0 / 3.0):
    best = None
    for rows in range(1, int(num_images) + 1):
        cols = int(np.ceil(num_images / rows))
        if cols < rows:
            continue
        ratio = cols / rows
        diff = abs(ratio - target_ratio)
        empty = (rows * cols) - num_images
        candidate = (diff, empty, rows, cols)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return 1, int(num_images)
    return best[2], best[3]


def _make_image_grid(images, rows: int, cols: int):
    if not images:
        raise ValueError("No images provided for grid.")
    height, width, channels = images[0].shape
    grid = np.zeros((rows * height, cols * width, channels), dtype=images[0].dtype)
    for idx, image in enumerate(images):
        row = idx // cols
        col = idx % cols
        if row >= rows:
            break
        y0 = row * height
        x0 = col * width
        grid[y0:y0 + height, x0:x0 + width] = image
    return grid


def _build_camera_basis(origin: np.ndarray, target: np.ndarray, up_hint=None):
    if up_hint is None:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    forward = target - origin
    forward = forward / (np.linalg.norm(forward) + 1e-12)
    if abs(float(np.dot(forward, up_hint))) > 0.99:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, up_hint)
    right = right / (np.linalg.norm(right) + 1e-12)
    up = np.cross(right, forward)
    up = up / (np.linalg.norm(up) + 1e-12)
    return forward.astype(np.float32), right.astype(np.float32), up.astype(np.float32)


def _resolve_ortho_extents(radius: float, image_width: int, image_height: int, ortho_scale: float):
    min_extent = 2.0 * float(radius) * float(ortho_scale)
    aspect = float(image_width) / float(image_height)
    if aspect >= 1.0:
        ortho_height = min_extent
        ortho_width = min_extent * aspect
    else:
        ortho_width = min_extent
        ortho_height = min_extent / aspect
    return float(ortho_width), float(ortho_height)


def _sphere_bbox_from_params(center: np.ndarray, radius: float):
    center = np.asarray(center, dtype=np.float32).reshape(3)
    extent = np.array([radius, radius, radius], dtype=np.float32)
    bbox_min = center - extent
    bbox_max = center + extent
    return bbox_min, bbox_max


def _estimate_px_batch(
    positions: np.ndarray,
    normals: np.ndarray,
    tree: cKDTree,
    photon_dirs: np.ndarray,
    total_photons: int,
    knn_k: int,
    search_k: int,
    use_hemisphere: bool,
    hemisphere_mask: Optional[np.ndarray],
    estimator_mode: str = "knn",
    fixed_radius: Optional[float] = None,
    allow_k_eff: bool = True,
    photon_weights: Optional[np.ndarray] = None,
    total_weight: Optional[float] = None,
):
    return estimate_px_batch(
        positions=positions,
        normals=normals,
        tree=tree,
        photon_dirs=photon_dirs,
        total_photons=total_photons,
        knn_k=knn_k,
        search_k=search_k,
        use_hemisphere=use_hemisphere,
        hemisphere_mask=hemisphere_mask,
        estimator_mode=estimator_mode,
        fixed_radius=fixed_radius,
        allow_k_eff=allow_k_eff,
        workers=-1,
        return_stats=True,
        photon_weights=photon_weights,
        total_weight=total_weight,
    )


def _estimate_fixed_radius_auto_by_channel(
    trees: list[Optional[cKDTree]],
    photon_positions: list[np.ndarray],
    *,
    target_neighbors: int = 100,
    sample_count: int = 8192,
    quantile: float = 0.5,
    use_hemisphere: bool = False,
    hemisphere_keep_prob: float = 0.5,
    min_radius: float = 1e-6,
    photon_weights: Optional[list[Optional[np.ndarray]]] = None,
    weight_mode: str = "auto",
):
    return estimate_fixed_radius_auto_by_channel(
        trees=trees,
        photon_positions=photon_positions,
        target_neighbors=target_neighbors,
        sample_count=sample_count,
        quantile=quantile,
        use_hemisphere=use_hemisphere,
        hemisphere_keep_prob=hemisphere_keep_prob,
        min_radius=min_radius,
        workers=-1,
        photon_weights=photon_weights,
        weight_mode=weight_mode,
    )


def render_px_validation(
    *,
    epoch: int,
    output_dir: str,
    scene,
    sphere_center: np.ndarray,
    sphere_radius: float,
    photon_positions: list[np.ndarray],
    photon_dirs: list[np.ndarray],
    knn_k: int,
    search_k: int,
    estimator_mode: str,
    fixed_radius: Optional[float],
    fixed_radius_by_ch: Optional[list[float]],
    use_hemisphere: bool,
    report_insufficient: bool,
    num_views: int,
    height: int,
    width: int,
    ortho_scale: float,
    camera_radius: float | None,
    ray_tile_size: int,
    spp: int = 1,
    seed: int = 0,
    allow_k_eff: bool = True,
    save_separate_channels: bool = False,
    photon_weights: Optional[list[Optional[np.ndarray]]] = None,
    photon_total_weights: Optional[list[Optional[float]]] = None,
):
    os.makedirs(output_dir, exist_ok=True)
    if not photon_positions or all(pos.shape[0] == 0 for pos in photon_positions):
        raise RuntimeError("Photon map is empty; cannot render p(x).")

    trees = []
    totals = []
    for pos in photon_positions:
        if pos.shape[0] == 0:
            trees.append(None)
            totals.append(0)
        else:
            trees.append(cKDTree(pos))
            totals.append(int(pos.shape[0]))

    if camera_radius is None:
        camera_radius = float(sphere_radius) * 2.0
    camera_radius = float(camera_radius)

    ortho_width, ortho_height = _resolve_ortho_extents(sphere_radius, int(width), int(height), float(ortho_scale))
    shell_radius_sq = float(sphere_radius) * float(sphere_radius)

    view_dirs = np.array(_fibonacci_sphere(int(num_views)), dtype=np.float32)
    view_dirs = view_dirs / (np.linalg.norm(view_dirs, axis=1, keepdims=True) + 1e-12)
    view_origins = sphere_center[None, :] + view_dirs * camera_radius

    base_px = (np.arange(int(width), dtype=np.float32) + 0.5) / float(width) - 0.5
    base_py = 0.5 - (np.arange(int(height), dtype=np.float32) + 0.5) / float(height)
    base_px_grid, base_py_grid = np.meshgrid(base_px, base_py)
    pixel_idx_grid = np.arange(int(height) * int(width), dtype=np.int32).reshape(int(height), int(width))
    rng = np.random.RandomState(int(seed) + int(epoch))

    images = []
    view_iter = tqdm(range(int(num_views)), desc="Validation views", unit="view")
    for view_id in view_iter:
        origin = view_origins[view_id].astype(np.float32)
        forward, right, up = _build_camera_basis(origin, sphere_center)

        img_accum = np.zeros((int(height) * int(width), 3), dtype=np.float32)
        spp = max(int(spp), 1)
        k_eff_points = [0, 0, 0]
        total_points = 0
        insufficient = [0, 0, 0]
        for spp_idx in range(spp):
            jitter_x = (rng.rand(int(height), int(width)).astype(np.float32) - 0.5) / float(width)
            jitter_y = (rng.rand(int(height), int(width)).astype(np.float32) - 0.5) / float(height)
            px_grid = base_px_grid + jitter_x
            py_grid = base_py_grid + jitter_y
            offset_x = px_grid * float(ortho_width)
            offset_y = py_grid * float(ortho_height)
            in_sphere = (offset_x * offset_x + offset_y * offset_y) <= shell_radius_sq

            offsets = offset_x[..., None] * right.reshape(1, 1, 3) + offset_y[..., None] * up.reshape(1, 1, 3)
            origins = origin.reshape(1, 1, 3) + offsets
            dirs = np.broadcast_to(forward.reshape(1, 1, 3), origins.shape)

            origins_flat = origins.reshape(-1, 3).astype(np.float32)
            dirs_flat = dirs.reshape(-1, 3).astype(np.float32)
            pixel_idx_flat = pixel_idx_grid.reshape(-1)
            in_sphere_flat = in_sphere.reshape(-1)
            origins_flat = origins_flat[in_sphere_flat]
            dirs_flat = dirs_flat[in_sphere_flat]
            pixel_idx_flat = pixel_idx_flat[in_sphere_flat]

            total_rays = int(origins_flat.shape[0])
            tile = int(ray_tile_size) if int(ray_tile_size) > 0 else total_rays

            img_flat = np.zeros((int(height) * int(width), 3), dtype=np.float32)
            tile_iter = tqdm(
                range(0, total_rays, tile),
                desc=f"View {view_id + 1}/{int(num_views)} spp {spp_idx + 1}/{spp}",
                unit="tile",
                leave=False,
            )
            for start in tile_iter:
                end = min(total_rays, start + tile)
                origins_tile = origins_flat[start:end]
                dirs_tile = dirs_flat[start:end]
                pixel_tile = pixel_idx_flat[start:end]

                rays = mi.Ray3f(mi.Point3f(origins_tile.T), mi.Vector3f(dirs_tile.T))
                si = scene.ray_intersect(rays)
                hit_mask = np.array(si.is_valid(), dtype=bool)
                if not np.any(hit_mask):
                    continue
                pixel_hit = pixel_tile[hit_mask]
                lum_pos = np.array(si.p).T.astype(np.float32)[hit_mask]
                normals = np.array(si.n).T.astype(np.float32)[hit_mask]
                hemisphere_mask = None
                if use_hemisphere:
                    flags = si.bsdf().flags()
                    two_sided = mi.has_flag(flags, mi.BSDFFlags.FrontSide) & mi.has_flag(flags, mi.BSDFFlags.BackSide)
                    two_sided = np.array(two_sided, dtype=bool)[hit_mask]
                    hemisphere_mask = ~two_sided
                normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)

                px_rgb = np.zeros((lum_pos.shape[0], 3), dtype=np.float32)
                total_points += lum_pos.shape[0]
                for ch in range(3):
                    if totals[ch] == 0:
                        continue
                    fixed_radius_ch = fixed_radius
                    if fixed_radius_by_ch is not None and ch < len(fixed_radius_by_ch):
                        fixed_radius_ch = float(fixed_radius_by_ch[ch])
                    weights_ch = None
                    total_weight_ch = None
                    if photon_weights is not None and ch < len(photon_weights):
                        weights_ch = photon_weights[ch]
                    if photon_total_weights is not None and ch < len(photon_total_weights):
                        total_weight_ch = photon_total_weights[ch]
                    px_vals, stats = _estimate_px_batch(
                        lum_pos,
                        normals,
                        trees[ch],
                        photon_dirs[ch],
                        totals[ch],
                        knn_k,
                        search_k,
                        use_hemisphere,
                        hemisphere_mask,
                        estimator_mode=estimator_mode,
                        fixed_radius=fixed_radius_ch,
                        allow_k_eff=allow_k_eff,
                        photon_weights=weights_ch,
                        total_weight=total_weight_ch,
                    )
                    px_rgb[:, ch] = px_vals
                    if stats["k_eff_used"]:
                        k_eff_points[ch] += stats["k_eff_count"]
                    insufficient[ch] += stats["insufficient"]
                img_flat[pixel_hit] = px_rgb

            img_accum += img_flat

        img_accum /= float(spp)
        images.append(img_accum.reshape(int(height), int(width), 3))
        if report_insufficient and any(count > 0 for count in insufficient):
            tqdm.write(
                f"[Validation] View {view_id + 1}/{int(num_views)}: insufficient neighbors "
                f"R={insufficient[0]} G={insufficient[1]} B={insufficient[2]} "
                f"of {total_points} points; k_eff applied "
                f"R={k_eff_points[0]} G={k_eff_points[1]} B={k_eff_points[2]}."
            )

    rows, cols = _choose_grid_shape(len(images))
    grid = _make_image_grid(images, rows, cols)
    px_path = os.path.join(output_dir, f"validation_fibonacci_px_{int(num_views):02d}_{int(epoch):05d}.exr")
    save_exr(px_path, grid)
    if save_separate_channels:
        rgb = grid
        for idx, suffix in enumerate(("r", "g", "b")):
            single = np.zeros_like(rgb)
            single[..., idx] = rgb[..., idx]
            channel_path = os.path.join(
                output_dir,
                f"validation_fibonacci_px_{suffix}_{int(num_views):02d}_{int(epoch):05d}.exr",
            )
            save_exr(channel_path, single)
    return px_path


def main():
    global log_file_handle
    args = parse_yaml_args()
    if not hasattr(args, "xml_file"):
        raise ValueError("Missing xml_file in config.")

    use_gpu = torch.cuda.is_available() and bool(getattr(args, "use_gpu_for_online_datagen", True))
    variant = "cuda_ad_rgb" if use_gpu and "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb"
    mi.set_variant(variant)

    output_root = getattr(args, "output_dir", None)
    if output_root is None:
        experiments_dir = getattr(args, "experiments_dir", "experiments")
        dataset_name = os.path.splitext(os.path.basename(args.xml_file))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_root = os.path.join(experiments_dir, f"{timestamp}_photon_map_{dataset_name}")
    output_root = str(output_root)
    os.makedirs(output_root, exist_ok=True)

    log_path = os.path.join(output_root, "photon_map_log.txt")
    log_file_handle = open(log_path, "w", encoding="utf-8")

    log_print(f"Loading scene from: {args.xml_file}")
    scene = mi.load_file(args.xml_file)
    bbox = scene.bbox()
    bbox_min_np = np.array(bbox.min, dtype=np.float32)
    bbox_max_np = np.array(bbox.max, dtype=np.float32)

    sphere_center_base, sphere_radius_base = bounding_sphere_from_vertices(args.xml_file)
    if hasattr(args, "sphere_center") and args.sphere_center:
        sphere_center_base = np.array(args.sphere_center, dtype=np.float32)
    if hasattr(args, "sphere_radius") and args.sphere_radius:
        sphere_radius = float(args.sphere_radius)
        multiplier = 1.0
    else:
        multiplier = float(getattr(args, "sphere_radius_multiplier", SPHERE_RADIUS_SHELL_MULTIPLIER))
        sphere_radius = float(sphere_radius_base) * multiplier
    sphere_center_np = sphere_center_base
    log_print(f"Sphere center: {sphere_center_np}, radius: {sphere_radius:.3f}")

    shell_bbox_min_np, shell_bbox_max_np = _sphere_bbox_from_params(sphere_center_np, sphere_radius)
    bbox_min = torch.from_numpy(bbox_min_np)
    bbox_max = torch.from_numpy(bbox_max_np)
    bbox_multiplier = getattr(args, "bbox_multiplier", 10.0)
    bbox_center = (bbox_min + bbox_max) / 2.0
    bbox_size = bbox_max - bbox_min
    bbox_min_scaled = bbox_center - bbox_size * bbox_multiplier / 2.0
    bbox_max_scaled = bbox_center + bbox_size * bbox_multiplier / 2.0

    coords_pos = getattr(args, "coords_pos", "spherical")
    coords_dir = getattr(args, "coords_dir", "spherical")
    buffer_capacity = getattr(args, "online_capacity", 100000)
    online_max_depth = int(getattr(args, "online_max_depth", -1))
    configured_online_rr_depth = int(getattr(args, "online_rr_depth", 5))
    online_sample_scheme = resolve_online_sample_scheme(
        getattr(args, "online_sample_scheme", None)
    )
    use_thp_weighted = online_sample_scheme == "thp_weighted"
    online_rr_depth = configured_online_rr_depth if use_thp_weighted else 1
    dir_world_space = bool(getattr(args, "dir_world_space", False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_print(f"Creating GPU buffer with capacity {buffer_capacity}")
    log_print(f"[OnlineSampling] scheme={online_sample_scheme}")
    log_print(f"Online light tracing max depth: {online_max_depth}")
    if use_thp_weighted:
        log_print(
            f"Online light tracing rr_depth: {online_rr_depth} "
            "(thp_weighted: per-photon throughput weight = L * p_keep)"
        )
    else:
        log_print(
            "Online light tracing rr_depth: 1 "
            f"(online_rr_depth={configured_online_rr_depth} ignored; rejection_sampling forces rr_depth=1)"
        )
    gpu_buffer = SimpleGPUBuffer(
        scene=scene,
        capacity=buffer_capacity,
        device=device,
        sphere_center=torch.from_numpy(sphere_center_np),
        sphere_radius=sphere_radius,
        bbox_min=bbox_min_scaled,
        bbox_max=bbox_max_scaled,
        bbox_min_lum=torch.from_numpy(shell_bbox_min_np),
        bbox_max_lum=torch.from_numpy(shell_bbox_max_np),
        coords_pos=coords_pos,
        coords_dir=coords_dir,
        dir_world_space=dir_world_space,
        max_depth=online_max_depth,
        rr_depth=online_rr_depth,
        online_sample_scheme=online_sample_scheme,
        log_refill_progress=bool(getattr(args, "photon_log_refill_progress", True)),
        log_refill_every=int(getattr(args, "photon_log_refill_every", 16)),
    )

    batch_size = int(getattr(args, "online_chunk_size", 24576) * getattr(args, "num_chunks", 4))
    photons_per_epoch = int(getattr(args, "photon_samples_per_epoch", batch_size))
    if photons_per_epoch <= 0:
        raise ValueError("photon_samples_per_epoch must be > 0.")

    knn_k = int(getattr(args, "photon_knn_k", 50))
    search_k = int(getattr(args, "photon_knn_search_k", knn_k * 4))
    estimator_mode = str(getattr(args, "photon_px_estimator", "knn")).strip().lower()
    if estimator_mode in {"fixed", "radius"}:
        estimator_mode = "fixed_radius"
    if estimator_mode not in {"knn", "fixed_radius"}:
        raise ValueError("photon_px_estimator must be one of: knn, fixed_radius")
    fixed_radius_raw = getattr(args, "photon_fixed_radius", None)
    fixed_radius = None
    fixed_radius_auto = False
    if estimator_mode == "fixed_radius":
        if fixed_radius_raw is None:
            fixed_radius_auto = True
        else:
            fixed_radius_str = str(fixed_radius_raw).strip().lower()
            if fixed_radius_str in {"", "auto", "none"}:
                fixed_radius_auto = True
            else:
                fixed_radius = float(fixed_radius_raw)
    auto_radius_target_neighbors = int(getattr(args, "photon_fixed_radius_auto_k", 100))
    auto_radius_sample_count = int(getattr(args, "photon_fixed_radius_auto_samples", 8192))
    auto_radius_quantile = float(getattr(args, "photon_fixed_radius_auto_quantile", 0.5))
    auto_radius_hemisphere_keep_prob = float(getattr(args, "photon_fixed_radius_auto_hemisphere_keep_prob", 0.5))
    auto_radius_min = float(getattr(args, "photon_fixed_radius_auto_min", 1e-6))
    auto_radius_weight_mode = str(getattr(args, "photon_fixed_radius_auto_weight_mode", "count") or "count")
    if estimator_mode == "fixed_radius":
        if fixed_radius_auto:
            if auto_radius_target_neighbors <= 0:
                raise ValueError("photon_fixed_radius_auto_k must be > 0.")
            if auto_radius_sample_count <= 0:
                raise ValueError("photon_fixed_radius_auto_samples must be > 0.")
        elif fixed_radius is None or (not np.isfinite(fixed_radius)) or fixed_radius <= 0.0:
            raise ValueError("photon_fixed_radius must be > 0 when photon_px_estimator='fixed_radius'.")
    n_epochs = int(getattr(args, "n_epochs", 1))
    kdtree_leafsize = int(getattr(args, "photon_kdtree_leafsize", 16))
    kdtree_balanced_tree = bool(getattr(args, "photon_kdtree_balanced_tree", True))
    kdtree_compact_nodes = bool(getattr(args, "photon_kdtree_compact_nodes", True))
    kdtree_parallel_build = bool(getattr(args, "photon_kdtree_parallel_build", True))
    kdtree_dir = getattr(args, "photon_kdtree_dir", None)
    if kdtree_dir is None:
        kdtree_dir = os.path.join(output_root, "photon_kdtrees")

    val_views = int(getattr(args, "validation_fibonacci_views", 0) or 0)
    val_height = int(getattr(args, "validation_height", 256))
    val_width = int(getattr(args, "validation_width", 256))
    val_ortho_scale = float(getattr(args, "validation_ortho_scale", 1.05))
    val_camera_radius = getattr(args, "validation_camera_radius", None)
    val_ray_tile_size = int(getattr(args, "validation_ray_tile_size", 65536))
    val_spp = int(getattr(args, "validation_spp", 1))
    val_seed = int(getattr(args, "validation_seed", 0))
    use_hemisphere = bool(getattr(args, "photon_use_hemisphere_filter", True))
    two_sided_emitters = bool(getattr(args, "photon_two_sided_emitters", False))
    if two_sided_emitters:
        use_hemisphere = False
    allow_k_eff = bool(getattr(args, "photon_allow_k_eff", True))
    report_insufficient = bool(getattr(args, "photon_report_insufficient", True))
    save_separate_channels = bool(getattr(args, "photon_save_separate_channels", False))

    log_print(
        f"Photon map settings: photons_per_epoch={photons_per_epoch}, "
        f"k={knn_k}, search_k={search_k}, epochs={n_epochs}, estimator={estimator_mode}, "
        f"fixed_radius={'auto' if fixed_radius_auto else fixed_radius}"
    )
    if estimator_mode == "fixed_radius" and fixed_radius_auto:
        log_print(
            "Fixed-radius auto settings: "
            f"k={auto_radius_target_neighbors}, samples={auto_radius_sample_count}, "
            f"quantile={auto_radius_quantile}, hemisphere_keep_prob={auto_radius_hemisphere_keep_prob}, "
            f"min={auto_radius_min}, weight_mode={auto_radius_weight_mode}"
        )
    log_print(
        "KDTree settings: "
        f"leafsize={kdtree_leafsize}, balanced_tree={kdtree_balanced_tree}, "
        f"compact_nodes={kdtree_compact_nodes}, parallel_build={kdtree_parallel_build}"
    )

    photons_pos = [[], [], []]
    photons_dir = [[], [], []]
    photons_weight = [[], [], []] if use_thp_weighted else None
    stored_bytes = 0
    photon_pos_span = shell_bbox_max_np - shell_bbox_min_np
    photon_pos_span = np.where(photon_pos_span == 0, 1.0, photon_pos_span)

    photon_map_dir = os.path.join(output_root, "photon_maps")
    validation_dir = os.path.join(output_root, "validation")
    os.makedirs(photon_map_dir, exist_ok=True)
    os.makedirs(validation_dir, exist_ok=True)

    start_time = time.time()
    for epoch in range(1, n_epochs + 1):
        collected = 0
        collection_batches = 0
        collect_bar = tqdm(total=photons_per_epoch, desc=f"Collecting photons (epoch {epoch}/{n_epochs})", unit="photons")
        while collected < photons_per_epoch:
            batch = gpu_buffer.get_batch(min(batch_size, photons_per_epoch - collected))
            pos_norm = batch["ray_pos_lum"].detach().cpu().numpy().astype(np.float32)
            dirs_3d = batch.get("ray_dir_3d")
            if dirs_3d is not None:
                dirs = dirs_3d.detach().cpu().numpy().astype(np.float32)
            else:
                raise RuntimeError("ray_dir_3d missing from GPU buffer; update SimpleGPUBuffer.")
            dirs_norm = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
            ch_mask = batch.get("ch_mask")
            if ch_mask is None:
                raise RuntimeError("ch_mask missing from GPU buffer; update SimpleGPUBuffer.")
            ch_idx = ch_mask.detach().cpu().numpy().astype(np.int64)
            if ch_idx.ndim > 1:
                ch_idx = ch_idx.reshape(-1)
            weights_np = None
            if use_thp_weighted:
                weight_t = batch.get("photon_weight")
                if weight_t is None:
                    raise RuntimeError(
                        "photon_weight missing from GPU buffer; thp_weighted requires SimpleGPUBuffer "
                        "to emit per-photon weight."
                    )
                weights_np = weight_t.detach().cpu().numpy().astype(np.float32).reshape(-1)
            pos_world = (pos_norm * 0.5 + 0.5) * photon_pos_span + shell_bbox_min_np
            for c in range(3):
                mask = ch_idx == c
                if np.any(mask):
                    pos_chunk = np.ascontiguousarray(pos_world[mask], dtype=np.float32)
                    dir_chunk = np.ascontiguousarray(dirs_norm[mask], dtype=np.float32)
                    photons_pos[c].append(pos_chunk)
                    photons_dir[c].append(dir_chunk)
                    stored_bytes += int(pos_chunk.nbytes + dir_chunk.nbytes)
                    if photons_weight is not None and weights_np is not None:
                        w_chunk = np.ascontiguousarray(weights_np[mask], dtype=np.float32)
                        photons_weight[c].append(w_chunk)
                        stored_bytes += int(w_chunk.nbytes)
            collected += pos_world.shape[0]
            collection_batches += 1
            collect_bar.update(int(pos_world.shape[0]))
            check_every = max(int(getattr(args, "memory_guard_check_every_batches", 8)), 1)
            if collection_batches % check_every == 0:
                _check_memory_guard(
                    args=args,
                    stage="collection",
                    stored_bytes=stored_bytes,
                    collected=collected,
                    photons_target=photons_per_epoch,
                )
        collect_bar.close()

        _check_memory_guard(
            args=args,
            stage="before_concatenate",
            stored_bytes=stored_bytes,
            extra_headroom_bytes=stored_bytes,
            collected=collected,
            photons_target=photons_per_epoch,
        )

        all_pos = []
        all_dir = []
        all_weights = [None, None, None]
        total_stored = 0
        for c in range(3):
            pos_c = np.concatenate(photons_pos[c], axis=0) if photons_pos[c] else np.zeros((0, 3), dtype=np.float32)
            dir_c = np.concatenate(photons_dir[c], axis=0) if photons_dir[c] else np.zeros((0, 3), dtype=np.float32)
            all_pos.append(pos_c)
            all_dir.append(dir_c)
            total_stored += int(pos_c.shape[0])
            if photons_weight is not None:
                w_c = (
                    np.concatenate(photons_weight[c], axis=0)
                    if photons_weight[c]
                    else np.zeros((0,), dtype=np.float32)
                )
                all_weights[c] = w_c
        log_print(
            "Epoch "
            f"{epoch}: total photons stored = {total_stored} "
            f"(R={all_pos[0].shape[0]}, G={all_pos[1].shape[0]}, B={all_pos[2].shape[0]})"
        )
        if photons_weight is not None:
            log_print(
                "Epoch "
                f"{epoch}: photon weight sums "
                f"R={float(np.sum(all_weights[0], dtype=np.float64)):.6g}, "
                f"G={float(np.sum(all_weights[1], dtype=np.float64)):.6g}, "
                f"B={float(np.sum(all_weights[2], dtype=np.float64)):.6g}"
            )

        concat_bytes = sum(int(pos.nbytes + dir.nbytes) for pos, dir in zip(all_pos, all_dir))
        _check_memory_guard(
            args=args,
            stage="before_kdtree_build",
            stored_bytes=stored_bytes,
            extra_headroom_bytes=concat_bytes,
            collected=collected,
            photons_target=photons_per_epoch,
        )

        map_path = os.path.join(photon_map_dir, f"photon_map_epoch{epoch:05d}.npz")
        photon_map_payload = {
            "positions_r": all_pos[0],
            "directions_r": all_dir[0],
            "positions_g": all_pos[1],
            "directions_g": all_dir[1],
            "positions_b": all_pos[2],
            "directions_b": all_dir[2],
            "epoch": epoch,
            "online_sample_scheme": online_sample_scheme,
        }
        if photons_weight is not None:
            photon_map_payload["weights_r"] = all_weights[0]
            photon_map_payload["weights_g"] = all_weights[1]
            photon_map_payload["weights_b"] = all_weights[2]
        np.savez(map_path, **photon_map_payload)
        log_print(f"[PhotonMap] Saved to {map_path}")

        trees, totals, _ = build_kdtrees(
            all_pos,
            leafsize=kdtree_leafsize,
            balanced_tree=kdtree_balanced_tree,
            compact_nodes=kdtree_compact_nodes,
            parallel=kdtree_parallel_build,
            log=log_print,
        )
        kdtree_path = save_kdtrees(
            kdtree_dir,
            epoch,
            trees,
            totals,
            leafsize=kdtree_leafsize,
            balanced_tree=kdtree_balanced_tree,
            compact_nodes=kdtree_compact_nodes,
            photon_map_path=map_path,
        )
        log_print(f"[KDTree] Saved to {kdtree_path}")

        fixed_radius_by_ch = None
        if estimator_mode == "fixed_radius":
            if fixed_radius_auto:
                fixed_radius_by_ch = _estimate_fixed_radius_auto_by_channel(
                    trees=trees,
                    photon_positions=all_pos,
                    target_neighbors=auto_radius_target_neighbors,
                    sample_count=auto_radius_sample_count,
                    quantile=auto_radius_quantile,
                    use_hemisphere=use_hemisphere,
                    hemisphere_keep_prob=auto_radius_hemisphere_keep_prob,
                    min_radius=auto_radius_min,
                    photon_weights=all_weights if photons_weight is not None else None,
                    weight_mode=auto_radius_weight_mode,
                )
                log_print(
                    "[PhotonMap] Auto fixed radius (epoch {epoch}): R={r:.6g}, G={g:.6g}, B={b:.6g}".format(
                        epoch=epoch,
                        r=fixed_radius_by_ch[0],
                        g=fixed_radius_by_ch[1],
                        b=fixed_radius_by_ch[2],
                    )
                )
            else:
                fixed_radius_by_ch = [float(fixed_radius)] * 3

        if val_views > 0:
            px_path = render_px_validation(
                epoch=epoch,
                output_dir=validation_dir,
                scene=scene,
                sphere_center=sphere_center_np,
                sphere_radius=sphere_radius,
                photon_positions=all_pos,
                photon_dirs=all_dir,
                knn_k=knn_k,
                search_k=search_k,
                estimator_mode=estimator_mode,
                fixed_radius=fixed_radius,
                fixed_radius_by_ch=fixed_radius_by_ch,
                use_hemisphere=use_hemisphere,
                report_insufficient=report_insufficient,
                num_views=val_views,
                height=val_height,
                width=val_width,
                ortho_scale=val_ortho_scale,
                camera_radius=val_camera_radius,
                ray_tile_size=val_ray_tile_size,
                spp=val_spp,
                seed=val_seed,
                allow_k_eff=allow_k_eff,
                save_separate_channels=save_separate_channels,
                photon_weights=all_weights if photons_weight is not None else None,
                photon_total_weights=None,
            )
            log_print(f"[Validation] Saved p(x) grid to {px_path}")

    elapsed = time.time() - start_time
    log_print(f"Completed in {elapsed / 3600:.2f} hours")


if __name__ == "__main__":
    main()
