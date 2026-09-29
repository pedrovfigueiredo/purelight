#!/usr/bin/env python
"""
Generate random-batch H5 distillation data using photon-map p(x) and NF p(w|x),
sampling per-sample ray origins in a shell [R_min, R_max] and shooting rays
uniformly over the inward spherical cap at each sampled origin.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
import gc
from dataclasses import replace
from typing import Tuple

# Running a file inside ``utils/`` places that directory at sys.path[0], where
# ``utils.py`` would shadow the ``utils`` namespace package. Fix the path before
# importing third-party modules, since one of them may itself import ``utils``.
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root in sys.path:
    sys.path.remove(repo_root)
sys.path.insert(0, repo_root)

import numpy as np
import torch
import h5py
from tqdm import tqdm

import mitsuba as mi

from configs.config_namespace import load_yaml, CfgNamespace, load_models_from_config
from models.distill_torch_tcnn import (
    TorchDistillTCNNChannelOneHot,
    load_tcnn_config,
)
from utils.distill_teacher_common import (
    load_L_int_from_cfg as _load_L_int_from_cfg,
    select_conditional_model as _select_conditional_model,
    load_model_checkpoint as _load_model_checkpoint,
    log_prob_tiled as _log_prob_tiled,
    resolve_cfg_relative_path as _resolve_cfg_relative_path,
    resolve_hemisphere_base_dim as _resolve_hemisphere_base_dim,
    log_prob_hemisphere_tiled as _log_prob_hemisphere_tiled,
    add_teacher_photon_density_args as _add_teacher_photon_density_args,
    resolve_teacher_photon_density_options as _resolve_teacher_photon_density_options,
    resolve_teacher_fixed_radius_by_channel as _resolve_teacher_fixed_radius_by_channel,
    format_teacher_photon_density_logs as _format_teacher_photon_density_logs,
)
from utils.utils import (
    bounding_sphere_from_vertices,
    map_directions_to_2D_torch,
    map_directions_to_dual_disk_orthographic_torch,
    map_world_dirs_to_uv_torch,
    kdir_from_coords_torch,
)
from utils.utils_photon_px import estimate_px_batch as _estimate_px_batch
from utils.photon_kdtree_cache import (
    load_kdtrees,
    parse_epoch_from_path,
    resolve_kdtree_path,
)
from utils.shell_sampling_config import resolve_shell_multipliers


SPHERE_RADIUS_SHELL_MULTIPLIER = 1.0 + 1e-3

if "cuda_ad_rgb" in mi.variants():
    mi.set_variant("cuda_ad_rgb")
else:
    mi.set_variant("llvm_ad_rgb")

def _apply_set_overrides(args: CfgNamespace, overrides: list[str]) -> None:
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override format (expected key=value): {override}")
        key, value = override.split("=", 1)
        if value.lower() in ["true", "false"]:
            value_casted = value.lower() == "true"
        else:
            try:
                value_casted = int(value)
            except ValueError:
                try:
                    value_casted = float(value)
                except ValueError:
                    value_casted = value
        setattr(args, key, value_casted)


def _resolve_photon_map_path(path: str | None, directory: str | None, epoch: int | None) -> str:
    if path:
        if os.path.isdir(path):
            directory = path
        else:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Photon map not found: {path}")
            return path

    if not directory:
        raise ValueError("Provide --photon_map or --photon_map_dir.")
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Photon map directory not found: {directory}")

    pattern = os.path.join(directory, "photon_map_epoch*.npz")
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No photon_map_epoch*.npz files found in {directory}")

    if epoch is None:
        return candidates[-1]

    epoch_re = re.compile(r"photon_map_epoch(\d+)\.npz")
    for cand in candidates:
        match = epoch_re.search(os.path.basename(cand))
        if match and int(match.group(1)) == int(epoch):
            return cand
    raise FileNotFoundError(f"Photon map for epoch {epoch} not found in {directory}")


def _random_sphere(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    d = rng.normal(size=(int(n_samples), 3)).astype(np.float32)
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    return d


def _sample_shell_points(
    n_samples: int,
    center: np.ndarray,
    radius_min: float,
    radius_max: float,
    rng: np.random.Generator,
    mode: str = "log_uniform",
) -> tuple[np.ndarray, np.ndarray]:
    n = int(n_samples)
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if float(radius_min) <= 0.0:
        raise ValueError(f"radius_min must be > 0, got {radius_min}.")
    if float(radius_max) < float(radius_min):
        raise ValueError(f"radius_max must be >= radius_min, got {radius_max} < {radius_min}.")

    dirs = _random_sphere(n, rng)
    if abs(float(radius_max) - float(radius_min)) <= 1e-12:
        radii = np.full((n,), float(radius_min), dtype=np.float32)
    else:
        u = rng.random(n, dtype=np.float32)
        if mode == "volume":
            r_min3 = float(radius_min) ** 3
            r_max3 = float(radius_max) ** 3
            radii = np.cbrt(u * (r_max3 - r_min3) + r_min3).astype(np.float32)
        elif mode == "uniform":
            radii = (u * (float(radius_max) - float(radius_min)) + float(radius_min)).astype(np.float32)
        elif mode == "log_uniform":
            log_min = np.log(float(radius_min))
            log_max = np.log(float(radius_max))
            radii = np.exp(u * (log_max - log_min) + log_min).astype(np.float32)
        else:
            raise ValueError(f"Unknown radius_sampling_mode: {mode}")

    origins = np.asarray(center, dtype=np.float32).reshape(1, 3) + dirs * radii[:, None]
    return origins.astype(np.float32), radii.astype(np.float32)


def _sample_inward_spherical_cap(
    axes: np.ndarray,
    sphere_radius: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    axes = np.asarray(axes, dtype=np.float32)
    if axes.ndim != 2 or axes.shape[1] != 3:
        raise ValueError(f"Expected axes shape (N,3), got {axes.shape}.")
    n = int(axes.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    dist = np.linalg.norm(axes, axis=1, keepdims=True)
    axes = axes / (dist + 1e-12)
    u1 = rng.random(n, dtype=np.float32)
    u2 = rng.random(n, dtype=np.float32)

    ratio = np.clip(float(sphere_radius) / (dist[:, 0] + 1e-12), 0.0, 1.0).astype(np.float32)
    cos_theta_c = np.sqrt(np.clip(1.0 - ratio * ratio, 0.0, 1.0)).astype(np.float32)
    cos_theta = (1.0 - u1 * (1.0 - cos_theta_c)).astype(np.float32)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta_c = np.arccos(cos_theta_c).astype(np.float32)
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta * cos_theta, 0.0, 1.0))
    phi = (2.0 * np.pi) * u2
    local_x = sin_theta * np.cos(phi)
    local_y = cos_theta
    local_z = sin_theta * np.sin(phi)

    up = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
    parallel = np.abs(np.sum(axes * up, axis=1)) > 0.99
    if np.any(parallel):
        up[parallel] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = np.cross(axes, up)
    right = right / (np.linalg.norm(right, axis=1, keepdims=True) + 1e-12)
    up = np.cross(right, axes)
    up = up / (np.linalg.norm(up, axis=1, keepdims=True) + 1e-12)

    world = (
        local_x[:, None] * right
        + local_y[:, None] * axes
        + local_z[:, None] * up
    )
    world = world / (np.linalg.norm(world, axis=1, keepdims=True) + 1e-12)
    return world.astype(np.float32), theta_c


def _intersect_rays(
    scene,
    origins: np.ndarray,
    dirs: np.ndarray,
    ray_tile_size: int,
    use_hemisphere: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    total_rays = int(origins.shape[0])
    ray_tile = int(ray_tile_size) if int(ray_tile_size) > 0 else total_rays
    hit_pos_list = []
    normal_list = []
    ray_dir_list = []
    ray_origin_list = []
    hemisphere_mask_list = [] if use_hemisphere else None

    for start in range(0, total_rays, ray_tile):
        end = min(total_rays, start + ray_tile)
        origins_tile = origins[start:end]
        dirs_tile = dirs[start:end]

        rays = mi.Ray3f(mi.Point3f(origins_tile.T), mi.Vector3f(dirs_tile.T))
        si = scene.ray_intersect(rays)
        hit_mask = np.array(si.is_valid(), dtype=bool)
        if not np.any(hit_mask):
            continue

        hit_pos_tile = np.array(si.p).T.astype(np.float32)[hit_mask]
        normal_tile = np.array(si.n).T.astype(np.float32)[hit_mask]
        ray_dir_tile = dirs_tile[hit_mask].astype(np.float32)
        ray_origin_tile = origins_tile[hit_mask].astype(np.float32)

        hit_pos_list.append(hit_pos_tile)
        normal_list.append(normal_tile)
        ray_dir_list.append(ray_dir_tile)
        ray_origin_list.append(ray_origin_tile)

        if hemisphere_mask_list is not None:
            flags = si.bsdf().flags()
            two_sided = mi.has_flag(flags, mi.BSDFFlags.FrontSide) & mi.has_flag(flags, mi.BSDFFlags.BackSide)
            two_sided = np.array(two_sided, dtype=bool)[hit_mask]
            hemisphere_mask_list.append(~two_sided)

    if not hit_pos_list:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty, empty, None

    hit_pos = np.concatenate(hit_pos_list, axis=0).astype(np.float32)
    normals = np.concatenate(normal_list, axis=0).astype(np.float32)
    ray_dir = np.concatenate(ray_dir_list, axis=0).astype(np.float32)
    ray_origin = np.concatenate(ray_origin_list, axis=0).astype(np.float32)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)

    hemisphere_mask = None
    if hemisphere_mask_list is not None:
        hemisphere_mask = np.concatenate(hemisphere_mask_list, axis=0).astype(bool)
    return hit_pos, normals, ray_dir, ray_origin, hemisphere_mask


def _distributed_env() -> Tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def _sharded_output_path(output_path: str, rank: int, world_size: int) -> str:
    if int(world_size) <= 1:
        return output_path
    root, ext = os.path.splitext(output_path)
    if not ext:
        ext = ".h5"
    return f"{root}.rank{int(rank):03d}of{int(world_size):03d}{ext}"


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate H5 distillation data using photon-map p(x) and NF p(w|x), "
            "sampling shell origins and inward spherical-cap rays."
        )
    )
    parser.add_argument("--config", type=str, required=True, help="YAML config for NF.")
    parser.add_argument("--set", action="append", default=[], help="Override config entries: --set key=value")
    parser.add_argument("--photon_map", type=str, default=None, help="Path to photon_map_epoch*.npz")
    parser.add_argument("--photon_map_dir", type=str, default=None, help="Directory containing photon_map_epoch*.npz")
    parser.add_argument("--photon_map_epoch", type=int, default=None, help="Epoch to load from photon_map_dir")
    parser.add_argument("--kdtree_dir", type=str, required=True, help="Directory containing cached KD-trees.")
    parser.add_argument("--output_path", type=str, default="data/appearance_samples_photonmap_nf_sphcap.h5")
    parser.add_argument("--n_batches", type=int, default=1024, help="Number of batches to generate (global across ranks).")
    parser.add_argument("--batch_size", type=int, default=2**18)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tile_size", type=int, default=None, help="Tile size for NF log_prob evaluation")
    parser.add_argument("--ray_tile_size", type=int, default=65536, help="Tile size for Mitsuba ray intersections")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Override checkpoint path for the NF model")
    _add_teacher_photon_density_args(parser, include_two_sided_emitters=True)
    parser.add_argument("--coords_dir", type=str, default=None, help="Override coords_dir for direction mapping")
    parser.add_argument(
        "--dir_space",
        choices=["world", "local"],
        default=None,
        help="Direction space of NF outputs (world = already world-space, local = normal frame).",
    )
    parser.add_argument(
        "--shell_min_multiplier",
        type=float,
        default=None,
        help="Shell minimum radius multiplier relative to sphere_radius.",
    )
    parser.add_argument(
        "--shell_max_multiplier",
        type=float,
        default=None,
        help="Shell maximum radius multiplier relative to sphere_radius.",
    )
    parser.add_argument(
        "--radius_sampling_mode",
        choices=["volume", "uniform", "log_uniform"],
        default="log_uniform",
        help="How to sample the radius between shell_min and shell_max.",
    )
    parser.add_argument(
        "--density_profile_samples",
        type=int,
        default=2048,
        help="Number of photon-map points per channel to profile fixed-radius neighbor counts at startup; 0 disables.",
    )
    return parser.parse_args()


def _profile_fixed_radius_neighbors(
    *,
    trees,
    photon_positions,
    fixed_radius_by_ch,
    rng: np.random.Generator,
    sample_count: int,
) -> None:
    if fixed_radius_by_ch is None or int(sample_count) <= 0:
        return

    names = ("R", "G", "B")
    for ch, name in enumerate(names):
        tree = trees[ch] if ch < len(trees) else None
        pos = photon_positions[ch] if ch < len(photon_positions) else None
        if tree is None or pos is None or int(pos.shape[0]) == 0:
            continue
        n = int(pos.shape[0])
        m = min(int(sample_count), n)
        if m == n:
            query = pos
        else:
            idx = rng.choice(n, size=m, replace=False)
            query = pos[idx]
        t0 = time.time()
        lengths = tree.query_ball_point(
            query,
            r=float(fixed_radius_by_ch[ch]),
            workers=-1,
            return_length=True,
        )
        elapsed = time.time() - t0
        lengths = np.asarray(lengths, dtype=np.int64)
        print(
            f"[PhotonDensityProfile] ch={name} samples={m} radius={float(fixed_radius_by_ch[ch]):.6g} "
            f"neighbors_mean={float(np.mean(lengths)):.1f} "
            f"p50={float(np.percentile(lengths, 50)):.1f} "
            f"p95={float(np.percentile(lengths, 95)):.1f} "
            f"max={int(np.max(lengths))} query_time={elapsed:.3f}s"
        )

def main():
    cli = _parse_args()
    rank, local_rank, world_size = _distributed_env()

    if int(cli.n_batches) <= 0:
        raise ValueError("--n_batches must be > 0.")
    if int(cli.batch_size) <= 0:
        raise ValueError("--batch_size must be > 0.")

    cfg_dict = load_yaml(cli.config)
    args = CfgNamespace(cfg_dict, cfg_path=cli.config)
    args.cfg_path = cli.config
    _apply_set_overrides(args, cli.set)

    photon_map_path = _resolve_photon_map_path(cli.photon_map, cli.photon_map_dir, cli.photon_map_epoch)
    epoch = cli.photon_map_epoch
    if epoch is None:
        epoch = parse_epoch_from_path(photon_map_path)
    output_path_base = os.path.abspath(cli.output_path)
    output_path = _sharded_output_path(output_path_base, rank, world_size)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    device = torch.device(cli.device if (cli.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda" and torch.cuda.is_available() and int(world_size) > 1:
        torch.cuda.set_device(int(local_rank))
        device = torch.device(f"cuda:{int(local_rank)}")
    rank_seed = int(cli.seed) + int(rank) * 1000
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    rng = np.random.default_rng(rank_seed)
    print(f"[Config] config={cli.config}")
    print(f"[Config] photon_map={photon_map_path}")
    print(f"[Config] output={output_path}")
    print(
        f"[Config] device={device}, seed={cli.seed}, rank_seed={rank_seed}, "
        f"rank={rank}, local_rank={local_rank}, world_size={world_size}"
    )

    xml_file = getattr(args, "xml_file", None)
    if not xml_file:
        raise ValueError("xml_file missing from config.")
    scene = mi.load_file(xml_file)

    sphere_center_base, sphere_radius_base = bounding_sphere_from_vertices(xml_file)
    if hasattr(args, "sphere_center") and args.sphere_center:
        sphere_center = np.array(args.sphere_center, dtype=np.float32)
    else:
        sphere_center = np.array(sphere_center_base, dtype=np.float32)
    if hasattr(args, "sphere_radius") and args.sphere_radius:
        sphere_radius = float(args.sphere_radius)
    else:
        multiplier = float(getattr(args, "sphere_radius_multiplier", SPHERE_RADIUS_SHELL_MULTIPLIER))
        sphere_radius = float(sphere_radius_base) * multiplier
    shell_min_multiplier, shell_max_multiplier = resolve_shell_multipliers(
        cli_shell_min=cli.shell_min_multiplier,
        cli_shell_max=cli.shell_max_multiplier,
        cfg_source=args,
    )
    shell_radius_min = float(sphere_radius) * float(shell_min_multiplier)
    shell_radius_max = float(sphere_radius) * float(shell_max_multiplier)
    print(
        f"[Sphere] center={sphere_center.tolist()} radius={sphere_radius:.6f} "
        f"shell_radius_min={shell_radius_min:.6f} shell_radius_max={shell_radius_max:.6f}"
    )

    # Match train_NF_simple_lumpos: normalize luminaire positions with sphere bbox.
    shell_bbox_min = sphere_center - np.float32(sphere_radius)
    shell_bbox_max = sphere_center + np.float32(sphere_radius)
    shell_span = shell_bbox_max - shell_bbox_min
    shell_span = np.where(shell_span == 0, 1.0, shell_span)

    coords_dir = cli.coords_dir or getattr(args, "coords_dir", None) or "spherical"
    dir_space = cli.dir_space or getattr(args, "dir_space", None)
    if dir_space is None:
        dir_world_space = getattr(args, "dir_world_space", None)
        if dir_world_space is not None:
            dir_space = "world" if bool(dir_world_space) else "local"
        else:
            dir_space = "local"
    if dir_space not in {"world", "local"}:
        raise ValueError(f"Unsupported dir_space '{dir_space}'. Expected 'world' or 'local'.")
    dir_frame_mode = "mesh_normal"
    print(f"[Dirs] coords_dir={coords_dir}, dir_space={dir_space}, dir_frame_mode={dir_frame_mode}")
    if dir_space == "local":
        print("[Dirs] local/mesh_normal mode uses luminaire normal frame for direction mapping.")

    models_dict = load_models_from_config(cli.config)
    model, model_cfg = _select_conditional_model(models_dict)
    model = model.to(device)
    ckpt_path = cli.ckpt_path or getattr(args, "ckpt_path", None)
    if ckpt_path is None:
        raise ValueError("Checkpoint path not found. Provide --ckpt_path or set visualization.ckpt_path in YAML.")
    ckpt = _load_model_checkpoint(model, ckpt_path, device)
    model.eval()
    torch.set_grad_enabled(False)
    print(f"[NF] model={model.__class__.__name__} ckpt={ckpt_path}")

    channel_conditioning = bool(model_cfg.get("channel_conditioning", getattr(args, "channel_conditioning", False)))
    hemisphere_conditioning = bool(model_cfg.get("hemisphere_conditioning", getattr(args, "hemisphere_conditioning", False)))
    dual_disk_mode = str(coords_dir).lower() == "dual_disk_orthographic"
    apply_cosine_correction = (dir_space == "world") and (not dual_disk_mode)
    print(f"[NF] channel_conditioning={channel_conditioning}")
    print(f"[NF] hemisphere_conditioning={hemisphere_conditioning}")
    print(f"[NF] apply_cosine_correction={apply_cosine_correction}")
    if hemisphere_conditioning and not dual_disk_mode:
        raise RuntimeError(
            "Model uses hemisphere_conditioning=true but coords_dir is not dual_disk_orthographic. "
            "This script only supports hemisphere conditioning with dual-disk direction mapping."
        )
    cond_dir_dim = int(model_cfg.get("condition_dim", 0))
    if dual_disk_mode and cond_dir_dim not in (5, 6):
        raise RuntimeError(
            f"dual_disk_orthographic requires condition_dim in {{5,6}}. Got {cond_dir_dim}."
        )
    if dual_disk_mode and not channel_conditioning:
        raise RuntimeError("dual_disk_orthographic requires channel_conditioning=true in the flow model.")
    if dual_disk_mode and not hemisphere_conditioning:
        raise RuntimeError("dual_disk_orthographic requires hemisphere_conditioning=true in the flow model.")

    hemisphere_net = None
    hem_base_dim = None
    if dual_disk_mode:
        hem_cfg_path = (
            model_cfg.get("hemisphere_tcnn_config")
            or getattr(args, "hemisphere_tcnn_config", "")
        )
        if not hem_cfg_path:
            raise RuntimeError("Missing hemisphere_tcnn_config for dual_disk_orthographic.")
        hem_cfg_path = _resolve_cfg_relative_path(str(hem_cfg_path), getattr(args, "cfg_path", None))
        if not os.path.exists(hem_cfg_path):
            raise FileNotFoundError(
                f"Hemisphere TCNN config not found: '{hem_cfg_path}'. "
                "Tried resolving relative to CWD, cfg directory, repo root, and repo_root/configs."
            )
        hem_tcnn_cfg = load_tcnn_config(hem_cfg_path)
        hem_base_dim = _resolve_hemisphere_base_dim(int(model_cfg.get("condition_dim", 5)), hem_tcnn_cfg)
        hemisphere_net = TorchDistillTCNNChannelOneHot(
            tcnn_config=hem_tcnn_cfg,
            base_input_dim=hem_base_dim,
            num_classes=3,
            output_dim=1,
        ).to(device)
        hem_state = ckpt.get("hemisphere_state_dict", None)
        if hem_state is None:
            raise RuntimeError("Checkpoint missing hemisphere_state_dict required for dual_disk_orthographic.")
        hemisphere_net.load_state_dict(hem_state, strict=False)
        hemisphere_net.eval()
        print(f"[NF] hemisphere_net=TorchDistillTCNNChannelOneHot cfg={hem_cfg_path} base_dim={hem_base_dim}")

    data = np.load(photon_map_path)
    pos_r = data.get("positions_r", np.zeros((0, 3), dtype=np.float32))
    pos_g = data.get("positions_g", np.zeros((0, 3), dtype=np.float32))
    pos_b = data.get("positions_b", np.zeros((0, 3), dtype=np.float32))
    dir_r = data.get("directions_r", np.zeros((0, 3), dtype=np.float32))
    dir_g = data.get("directions_g", np.zeros((0, 3), dtype=np.float32))
    dir_b = data.get("directions_b", np.zeros((0, 3), dtype=np.float32))
    weight_keys = ["weights_r", "weights_g", "weights_b"]
    present_weight_keys = [key for key in weight_keys if key in data.files]
    if present_weight_keys:
        raise RuntimeError(
            "Weighted photon maps are no longer supported here. "
            "Regenerate the photon map with train_photon_map_px.py, which now always uses rejection_sampling. "
            f"Found weight arrays: {present_weight_keys}."
        )

    positions_by_ch = [pos_r, pos_g, pos_b]
    dirs_by_ch = [dir_r, dir_g, dir_b]
    photon_map_sample_scheme = "rejection_sampling"
    counts = np.array([p.shape[0] for p in positions_by_ch], dtype=np.int64)
    if np.sum(counts) == 0:
        raise RuntimeError("Photon map is empty.")
    print(f"[PhotonMap] sample_scheme={photon_map_sample_scheme}")
    print(f"[PhotonMap] counts R={counts[0]} G={counts[1]} B={counts[2]}")
    print("[PhotonMap] unweighted count density enabled")

    kdtree_path = resolve_kdtree_path(cli.kdtree_dir, epoch=epoch, photon_map_path=photon_map_path)
    print(f"[KDTree] Loading {kdtree_path}")
    trees, kdtree_payload = load_kdtrees(kdtree_path)
    totals = kdtree_payload.get("totals", counts.tolist())
    totals = [int(total) for total in totals]

    density_opts = _resolve_teacher_photon_density_options(cli, args)
    density_opts = replace(density_opts, auto_radius_weight_mode="count", auto_radius_weight_search_k=None)
    knn_k = int(density_opts.knn_k)
    search_k = int(density_opts.search_k)
    use_hemisphere = bool(density_opts.use_hemisphere)
    allow_k_eff = bool(density_opts.allow_k_eff)
    estimator_mode = str(density_opts.estimator_mode)
    fixed_radius_by_ch = _resolve_teacher_fixed_radius_by_channel(
        density_opts,
        trees=trees,
        photon_positions=positions_by_ch,
    )
    for line in _format_teacher_photon_density_logs(density_opts, fixed_radius_by_ch):
        print(line)
    if estimator_mode == "fixed_radius":
        _profile_fixed_radius_neighbors(
            trees=trees,
            photon_positions=positions_by_ch,
            fixed_radius_by_ch=fixed_radius_by_ch,
            rng=rng,
            sample_count=int(cli.density_profile_samples),
        )

    L_int = _load_L_int_from_cfg(args, device)
    shell_center_t = torch.from_numpy(sphere_center).to(device=device, dtype=torch.float32)

    n_batches_global = int(cli.n_batches)
    batch_size = int(cli.batch_size)

    local_batch_indices = np.arange(n_batches_global, dtype=np.int32)[rank::world_size]
    local_num_batches = int(local_batch_indices.shape[0])
    if local_num_batches <= 0:
        raise RuntimeError(
            f"No local batches assigned for rank={rank} world_size={world_size}. "
            "Reduce WORLD_SIZE or increase n_batches."
        )

    queried_samples = int(local_num_batches) * int(batch_size)
    max_saved_samples = queried_samples
    buffer_capacity = int(2 * batch_size)
    print(
        f"[H5] queried_local_batches={local_num_batches} queried_global_batches={n_batches_global} "
        f"batch_size={batch_size} queried_samples={queried_samples} "
        f"origin_mode=random_shell_{cli.radius_sampling_mode} ray_mode=uniform_spherical_cap "
        f"shell_min_multiplier={shell_min_multiplier:.4f} shell_max_multiplier={shell_max_multiplier:.4f} "
        f"buffer_capacity={buffer_capacity}"
    )

    write_idx = 0
    written_batches = 0
    queried_batches = 0
    total_hit_samples = 0

    with h5py.File(output_path, "w") as f:
        f.attrs["batch_size"] = int(batch_size)
        f.attrs["n_batches_requested_global"] = int(n_batches_global)
        f.attrs["n_batches_requested_local"] = int(local_num_batches)
        f.attrs["n_batches_queried_global"] = int(n_batches_global)
        f.attrs["n_batches_queried_local"] = int(local_num_batches)
        f.attrs["num_batches"] = 0
        f.attrs["seed"] = int(cli.seed)
        f.attrs["coords_dir"] = coords_dir
        f.attrs["dir_space"] = dir_space
        f.attrs["dir_frame_mode"] = dir_frame_mode
        f.attrs["photon_map_path"] = photon_map_path
        f.attrs["kdtree_path"] = kdtree_path
        f.attrs["photon_map_weighted"] = False
        f.attrs["photon_map_sample_scheme"] = photon_map_sample_scheme
        f.attrs["origin_mode"] = f"random_shell_{cli.radius_sampling_mode}"
        f.attrs["radius_sampling_mode"] = cli.radius_sampling_mode
        f.attrs["ray_mode"] = "uniform_spherical_cap"
        f.attrs["shell_min_multiplier"] = float(shell_min_multiplier)
        f.attrs["shell_max_multiplier"] = float(shell_max_multiplier)
        f.attrs["shell_radius_min"] = float(shell_radius_min)
        f.attrs["shell_radius_max"] = float(shell_radius_max)
        f.attrs["query_mode"] = "single_pass_per_batch"
        f.attrs["buffer_capacity"] = int(buffer_capacity)
        f.attrs["rank"] = int(rank)
        f.attrs["local_rank"] = int(local_rank)
        f.attrs["world_size"] = int(world_size)
        f.attrs["output_path_base"] = output_path_base

        f.create_dataset("sphere_center", data=sphere_center.astype(np.float32))
        f.create_dataset("sphere_radius", data=np.array(sphere_radius, dtype=np.float32))
        f.create_dataset("bbox_min_lum", data=shell_bbox_min.astype(np.float32))
        f.create_dataset("bbox_max_lum", data=shell_bbox_max.astype(np.float32))
        f.create_dataset("L_int", data=L_int.detach().cpu().numpy().astype(np.float32))
        f.create_dataset("local_batch_indices", data=local_batch_indices.astype(np.int32))

        hit_pos_ds = f.create_dataset(
            "hit_pos",
            shape=(max_saved_samples, 3),
            maxshape=(None, 3),
            dtype=np.float32,
            compression="lzf",
            chunks=(batch_size, 3),
        )
        ray_dir_ds = f.create_dataset(
            "ray_dir",
            shape=(max_saved_samples, 3),
            maxshape=(None, 3),
            dtype=np.float32,
            compression="lzf",
            chunks=(batch_size, 3),
        )
        normal_ds = f.create_dataset(
            "normal",
            shape=(max_saved_samples, 3),
            maxshape=(None, 3),
            dtype=np.float32,
            compression="lzf",
            chunks=(batch_size, 3),
        )
        rayorigin_minus_center_ds = f.create_dataset(
            "rayorigin_minus_center",
            shape=(max_saved_samples, 3),
            maxshape=(None, 3),
            dtype=np.float32,
            compression="lzf",
            chunks=(batch_size, 3),
        )
        radiance_ds = f.create_dataset(
            "radiance",
            shape=(max_saved_samples, 3),
            maxshape=(None, 3),
            dtype=np.float32,
            compression="lzf",
            chunks=(batch_size, 3),
        )

        start_time = time.time()
        log_every = max(1, local_num_batches // 10)
        buffer_hit_pos = np.zeros((0, 3), dtype=np.float32)
        buffer_ray_dir = np.zeros((0, 3), dtype=np.float32)
        buffer_normal = np.zeros((0, 3), dtype=np.float32)
        buffer_rayorigin_minus_center = np.zeros((0, 3), dtype=np.float32)
        buffer_radiance = np.zeros((0, 3), dtype=np.float32)
        timing_sample = 0.0
        timing_intersect = 0.0
        timing_density = 0.0
        timing_nf = 0.0
        timing_buffer = 0.0
        timing_h5 = 0.0
        timing_gc = 0.0

        for local_batch_idx in tqdm(range(local_num_batches), desc=f"Batches(r{rank})", unit="batch"):
            global_batch_idx = int(local_batch_indices[local_batch_idx])
            queried_batches += 1

            timing_t0 = time.time()
            origins_draw, shell_radii_draw = _sample_shell_points(
                batch_size,
                sphere_center,
                float(shell_radius_min),
                float(shell_radius_max),
                rng,
                mode=cli.radius_sampling_mode,
            )
            inward_axes_draw = sphere_center.reshape(1, 3) - origins_draw
            dirs_draw, theta_c_draw = _sample_inward_spherical_cap(
                inward_axes_draw,
                float(sphere_radius),
                rng,
            )
            timing_sample += time.time() - timing_t0

            timing_t0 = time.time()
            hit_pos_draw, normals_draw, ray_dir_draw, ray_origin_draw, hemi_draw = _intersect_rays(
                scene,
                origins_draw,
                dirs_draw,
                int(cli.ray_tile_size),
                use_hemisphere,
            )
            timing_intersect += time.time() - timing_t0

            current_hits = int(hit_pos_draw.shape[0])
            if current_hits > 0:
                hit_pos = hit_pos_draw.astype(np.float32)
                normals_np = normals_draw.astype(np.float32)
                ray_dir = ray_dir_draw.astype(np.float32)
                rayorigin_minus_center = (ray_origin_draw.astype(np.float32) - sphere_center.reshape(1, 3)).astype(np.float32)
                hemisphere_mask = None
                if use_hemisphere and hemi_draw is not None:
                    hemisphere_mask = hemi_draw.astype(bool)

                px_rgb = np.zeros((current_hits, 3), dtype=np.float32)
                timing_t0 = time.time()
                for ch in range(3):
                    if totals[ch] == 0:
                        continue
                    px_vals = _estimate_px_batch(
                        hit_pos,
                        normals_np,
                        trees[ch],
                        dirs_by_ch[ch],
                        totals[ch],
                        knn_k,
                        search_k,
                        use_hemisphere,
                        hemisphere_mask,
                        estimator_mode=estimator_mode,
                        fixed_radius=None if fixed_radius_by_ch is None else float(fixed_radius_by_ch[ch]),
                        allow_k_eff=allow_k_eff,
                    )
                    px_rgb[:, ch] = px_vals
                timing_density += time.time() - timing_t0

                timing_t0 = time.time()
                pos_norm = (hit_pos - shell_bbox_min) / shell_span
                pos_norm = np.clip(pos_norm, 0.0, 1.0) * 2.0 - 1.0

                with torch.inference_mode():
                    hit_pos_t = torch.from_numpy(hit_pos).to(device=device, dtype=torch.float32)
                    pos_norm_t = torch.from_numpy(pos_norm).to(device=device, dtype=torch.float32)
                    normals_t = torch.from_numpy(normals_np).to(device=device, dtype=torch.float32)
                    ray_dir_t = torch.from_numpy(ray_dir).to(device=device, dtype=torch.float32)

                    condition_dim = int(model_cfg.get("condition_dim", 5))
                    normal_uv = None
                    normals_unit = None
                    if condition_dim == 3:
                        cond_base = pos_norm_t
                    elif condition_dim == 5:
                        normal_uv = map_directions_to_2D_torch(
                            ray_dir=normals_t,
                            coords_dir="spherical_full",
                            is_dir_local=True,
                        )
                        cond_base = torch.cat([pos_norm_t, normal_uv], dim=-1)
                    elif condition_dim == 6:
                        normals_unit = normals_t / (torch.norm(normals_t, dim=-1, keepdim=True) + 1e-12)
                        cond_base = torch.cat([pos_norm_t, normals_unit], dim=-1)
                    else:
                        raise ValueError(f"Unsupported condition_dim={condition_dim}; expected 3, 5, or 6.")

                    cond_hem_base = cond_base
                    if hemisphere_net is not None:
                        if hem_base_dim == 5:
                            if normal_uv is None:
                                normal_uv = map_directions_to_2D_torch(
                                    ray_dir=normals_t,
                                    coords_dir="spherical_full",
                                    is_dir_local=True,
                                )
                            cond_hem_base = torch.cat([pos_norm_t, normal_uv], dim=-1)
                        elif hem_base_dim == 6:
                            if normals_unit is None:
                                normals_unit = normals_t / (torch.norm(normals_t, dim=-1, keepdim=True) + 1e-12)
                            cond_hem_base = torch.cat([pos_norm_t, normals_unit], dim=-1)
                        else:
                            raise RuntimeError(f"Unsupported hemisphere base dim: {hem_base_dim}")

                    hem_label = None
                    if dual_disk_mode:
                        dir_uv, hem_label = map_directions_to_dual_disk_orthographic_torch(
                            ray_dir_world=ray_dir_t,
                            normal_world=normals_t,
                        )
                    else:
                        dir_uv = map_world_dirs_to_uv_torch(
                            ray_dir_world=ray_dir_t,
                            coords_dir=coords_dir,
                            dir_world_space=(dir_space == "world"),
                            dir_frame_mode="mesh_normal",
                            ray_pos_shell=hit_pos_t,
                            shell_center=shell_center_t,
                            normal_world=normals_t,
                        )
                    dir_uv01 = (dir_uv * 0.5) + 0.5

                    cond_flow = cond_base
                    if hemisphere_conditioning:
                        if hem_label is None:
                            raise RuntimeError("Missing hemisphere labels for hemisphere-conditioned flow model.")
                        hem_f = hem_label.to(dtype=cond_flow.dtype).unsqueeze(-1)
                        cond_flow = torch.cat([cond_flow, hem_f], dim=-1)

                    expected_cond_dim = getattr(model, "_condition_dim", None)
                    if expected_cond_dim is not None:
                        expected_before_channel = int(expected_cond_dim) - (1 if channel_conditioning else 0)
                        if int(cond_flow.shape[-1]) != int(expected_before_channel):
                            raise RuntimeError(
                                "Condition feature mismatch before channel append: "
                                f"got {int(cond_flow.shape[-1])}, expected {int(expected_before_channel)} "
                                f"(model._condition_dim={int(expected_cond_dim)}, channel_conditioning={channel_conditioning}, "
                                f"hemisphere_conditioning={hemisphere_conditioning})."
                            )

                    Kdir = kdir_from_coords_torch(dir_uv, coords_dir)
                    Kdir = torch.clamp(Kdir, min=1e-6)
                    px_t = torch.from_numpy(px_rgb).to(device=device, dtype=torch.float32)

                    if channel_conditioning:
                        log_prob_list = []
                        for ch in range(3):
                            ch_vec = torch.full((cond_flow.shape[0], 1), float(ch), device=device, dtype=cond_flow.dtype)
                            cond_ch = torch.cat([cond_flow, ch_vec], dim=-1)
                            log_prob_list.append(_log_prob_tiled(model, dir_uv01, cond_ch, cli.tile_size))
                        log_prob = torch.stack(log_prob_list, dim=-1)
                        p_w_given_x = log_prob.exp() / Kdir.unsqueeze(-1)
                    else:
                        log_prob = _log_prob_tiled(model, dir_uv01, cond_flow, cli.tile_size)
                        p_w_given_x = log_prob.exp() / Kdir
                        p_w_given_x = p_w_given_x.unsqueeze(-1).repeat(1, 3)

                    if dual_disk_mode:
                        if hemisphere_net is None:
                            raise RuntimeError("Missing hemisphere network for dual_disk_orthographic.")
                        if hem_label is None:
                            raise RuntimeError("Missing hemisphere labels in dual_disk_orthographic mode.")
                        if cond_hem_base is None:
                            raise RuntimeError("Missing hemisphere conditioning features for dual-disk mode.")

                        total = int(cond_hem_base.shape[0])
                        if channel_conditioning:
                            phem_list = []
                            for ch in range(3):
                                ch_vec = torch.full((total, 1), float(ch), device=device, dtype=cond_hem_base.dtype)
                                log_phem = _log_prob_hemisphere_tiled(
                                    hemisphere_net=hemisphere_net,
                                    cond_base=cond_hem_base,
                                    ch_scalar=ch_vec,
                                    hemisphere_label=hem_label,
                                    tile_size=cli.tile_size,
                                )
                                phem_list.append(log_phem.exp())
                            phem = torch.stack(phem_list, dim=-1)
                        else:
                            ch0 = torch.zeros((total, 1), device=device, dtype=cond_hem_base.dtype)
                            log_phem = _log_prob_hemisphere_tiled(
                                hemisphere_net=hemisphere_net,
                                cond_base=cond_hem_base,
                                ch_scalar=ch0,
                                hemisphere_label=hem_label,
                                tile_size=cli.tile_size,
                            )
                            phem = log_phem.exp().unsqueeze(-1).repeat(1, 3)
                        p_w_given_x = p_w_given_x * phem

                    radiance = px_t * p_w_given_x * L_int.view(1, 3)

                    if apply_cosine_correction:
                        view_dir = -ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
                        lum_n_unit = normals_t / (torch.norm(normals_t, dim=-1, keepdim=True) + 1e-12)
                        cos_term = torch.sum(view_dir * lum_n_unit, dim=-1)
                        cos_term = torch.clamp(cos_term.abs(), min=1e-6)
                        radiance = radiance / (cos_term.unsqueeze(-1) + 1e-6)
                timing_nf += time.time() - timing_t0

                timing_t0 = time.time()
                radiance_np = radiance.detach().cpu().numpy().astype(np.float32)
                buffer_hit_pos = np.concatenate([buffer_hit_pos, hit_pos], axis=0)
                buffer_ray_dir = np.concatenate([buffer_ray_dir, ray_dir], axis=0)
                buffer_normal = np.concatenate([buffer_normal, normals_np], axis=0)
                buffer_rayorigin_minus_center = np.concatenate([buffer_rayorigin_minus_center, rayorigin_minus_center], axis=0)
                buffer_radiance = np.concatenate([buffer_radiance, radiance_np], axis=0)
                total_hit_samples += current_hits
                timing_buffer += time.time() - timing_t0

                del hit_pos_t, pos_norm_t, normals_t, ray_dir_t, cond_base
                del px_t, radiance, radiance_np

            flushed_now = 0
            while int(buffer_hit_pos.shape[0]) >= batch_size:
                timing_t0 = time.time()
                write_start = write_idx
                write_end = write_idx + batch_size
                hit_pos_ds[write_start:write_end] = buffer_hit_pos[:batch_size]
                ray_dir_ds[write_start:write_end] = buffer_ray_dir[:batch_size]
                normal_ds[write_start:write_end] = buffer_normal[:batch_size]
                rayorigin_minus_center_ds[write_start:write_end] = buffer_rayorigin_minus_center[:batch_size]
                radiance_ds[write_start:write_end] = buffer_radiance[:batch_size]

                buffer_hit_pos = buffer_hit_pos[batch_size:]
                buffer_ray_dir = buffer_ray_dir[batch_size:]
                buffer_normal = buffer_normal[batch_size:]
                buffer_rayorigin_minus_center = buffer_rayorigin_minus_center[batch_size:]
                buffer_radiance = buffer_radiance[batch_size:]

                write_idx += batch_size
                written_batches += 1
                flushed_now += 1
                timing_h5 += time.time() - timing_t0

            timing_t0 = time.time()
            gc.collect()
            torch.cuda.empty_cache()
            timing_gc += time.time() - timing_t0

            if (local_batch_idx + 1) % log_every == 0 or (local_batch_idx + 1) == local_num_batches:
                elapsed = time.time() - start_time
                rate = (local_batch_idx + 1) / max(elapsed, 1e-6)
                eta = (local_num_batches - (local_batch_idx + 1)) / max(rate, 1e-6)
                print(
                    f"[Progress][rank {rank}] queried_batch {local_batch_idx + 1}/{local_num_batches} "
                    f"(global_batch={global_batch_idx}) hits={current_hits} flushed={flushed_now} "
                    f"shell_r_mean={float(np.mean(shell_radii_draw)):.4f} "
                    f"theta_c_mean_deg={float(np.degrees(np.mean(theta_c_draw))):.2f} "
                    f"buffered={int(buffer_hit_pos.shape[0])} written_batches={written_batches} "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
                )
                print(
                    f"[Timing][rank {rank}] cumulative_s "
                    f"sample={timing_sample:.1f} intersect={timing_intersect:.1f} "
                    f"density={timing_density:.1f} nf={timing_nf:.1f} "
                    f"buffer={timing_buffer:.1f} h5={timing_h5:.1f} gc={timing_gc:.1f}"
                )

        residual_buffer_samples = int(buffer_hit_pos.shape[0])
        final_total = int(written_batches) * int(batch_size)
        if final_total < max_saved_samples:
            hit_pos_ds.resize((final_total, 3))
            ray_dir_ds.resize((final_total, 3))
            normal_ds.resize((final_total, 3))
            rayorigin_minus_center_ds.resize((final_total, 3))
            radiance_ds.resize((final_total, 3))

        offsets = np.arange(0, final_total + batch_size, batch_size, dtype=np.int64)
        if offsets[-1] != final_total:
            offsets = np.append(offsets, np.array([final_total], dtype=np.int64))
        f.create_dataset("batch_offsets", data=offsets)
        f.attrs["num_batches"] = int(written_batches)
        f.attrs["queried_batches"] = int(queried_batches)
        f.attrs["queried_samples"] = int(queried_samples)
        f.attrs["saved_samples"] = int(final_total)
        f.attrs["total_hit_samples"] = int(total_hit_samples)
        f.attrs["residual_buffer_samples"] = int(residual_buffer_samples)

    print(
        f"[Done] Saved shell-origin + inward-spherical-cap training samples "
        f"to {output_path} (rank={rank}/{world_size}, queried_batches={queried_batches}, "
        f"saved_batches={written_batches}, total_hit_samples={total_hit_samples}, "
        f"residual_buffer_samples={residual_buffer_samples})"
    )


if __name__ == "__main__":
    main()
