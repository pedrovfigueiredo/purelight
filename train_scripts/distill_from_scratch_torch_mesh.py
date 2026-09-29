#!/usr/bin/env python
"""
Minimal PyTorch distillation for random-batch H5 datasets with normal conditioning.

Expected H5 layout (random-batches):
    - datasets: hit_pos (N,3), ray_dir (N,3), normal (N,3), radiance (N,3), batch_offsets (B+1,)
    - optional dataset: weights (N,)
  - datasets: sphere_center (3,), sphere_radius (scalar)
"""

import os
import sys
import argparse
import json
import random
import atexit
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from tqdm import tqdm

import mitsuba as mi

current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(current_dir)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

LOG_PRED_MAX = 80.0  # Avoid expm1 overflow in float32.
_TRAINING_LOG_FILE = None

from configs.config_namespace import load_yaml
from utils.utils import save_exr, map_directions_to_2D_torch, map_world_dirs_to_uv_torch
from utils.transforms_torch import world_to_local_torch
from datasets.h5_random_batch_sampler_mesh import (
    H5RandomBatchSamplerMesh,
    resolve_h5_paths,
)
from models.distill_torch_nets import TorchDistillNetwork
from models.distill_torch_tcnn import TorchDistillTCNN

if "cuda_ad_rgb" in mi.variants() and torch.cuda.is_available():
    mi.set_variant("cuda_ad_rgb")
else:
    mi.set_variant("llvm_ad_rgb")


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


class _TeeStream:
    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, data):
        self._primary.write(data)
        self._secondary.write(data)
        return len(data)

    def flush(self):
        self._primary.flush()
        self._secondary.flush()

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def isatty(self):
        return bool(getattr(self._primary, "isatty", lambda: False)())

    @property
    def encoding(self):
        return getattr(self._primary, "encoding", "utf-8")


def _setup_training_log(output_dir: str) -> str:
    global _TRAINING_LOG_FILE
    log_path = os.path.join(str(output_dir), "training.log")
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    _TRAINING_LOG_FILE = log_file
    stdout_orig = sys.stdout
    stderr_orig = sys.stderr
    sys.stdout = _TeeStream(stdout_orig, log_file)
    sys.stderr = _TeeStream(stderr_orig, log_file)

    def _cleanup():
        global _TRAINING_LOG_FILE
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        sys.stdout = stdout_orig
        sys.stderr = stderr_orig
        try:
            log_file.close()
        except Exception:
            pass
        _TRAINING_LOG_FILE = None

    atexit.register(_cleanup)
    return log_path


def _append_training_log_line(message: str):
    if _TRAINING_LOG_FILE is None:
        return
    text = str(message).rstrip("\n")
    _TRAINING_LOG_FILE.write(text + "\n")
    _TRAINING_LOG_FILE.flush()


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


def _infer_input_dim_from_encoding_cfg(encoding_cfg: dict) -> int | None:
    if not isinstance(encoding_cfg, dict):
        return None
    if "n_dims_to_encode" in encoding_cfg:
        try:
            return int(encoding_cfg["n_dims_to_encode"])
        except Exception:
            return None

    if str(encoding_cfg.get("otype", "")).lower() != "composite":
        return None

    nested = encoding_cfg.get("nested")
    if not isinstance(nested, list) or len(nested) == 0:
        return None

    total = 0
    for child in nested:
        child_dim = _infer_input_dim_from_encoding_cfg(child)
        if child_dim is None:
            return None
        total += int(child_dim)
    return int(total) if total > 0 else None


def _infer_tcnn_input_dim(tcnn_cfg: dict) -> int | None:
    if not isinstance(tcnn_cfg, dict):
        return None
    for key in ("input_dim", "n_input_dims"):
        if key in tcnn_cfg:
            try:
                return int(tcnn_cfg[key])
            except Exception:
                pass
    encoding_cfg = tcnn_cfg.get("encoding_config", tcnn_cfg.get("encoding"))
    return _infer_input_dim_from_encoding_cfg(encoding_cfg)


def _resolve_tcnn_input_mode(tcnn_input_mode: str, tcnn_input_dim: int) -> str:
    mode = str(tcnn_input_mode).lower()
    if mode == "auto":
        if int(tcnn_input_dim) == 7:
            return "uv2"
        if int(tcnn_input_dim) == 9:
            return "xyz3"
        raise ValueError(
            f"Unsupported inferred tcnn input_dim={tcnn_input_dim}. "
            "Use --tcnn_input_mode=uv2 or --tcnn_input_mode=xyz3 and matching --tcnn_input_dim."
        )
    if mode == "uv2":
        if int(tcnn_input_dim) != 7:
            raise ValueError(
                f"--tcnn_input_mode=uv2 expects input_dim=7 (got {tcnn_input_dim})."
            )
        return mode
    if mode == "xyz3":
        if int(tcnn_input_dim) != 9:
            raise ValueError(
                f"--tcnn_input_mode=xyz3 expects input_dim=9 (got {tcnn_input_dim})."
            )
        return mode
    raise ValueError(
        f"Unsupported --tcnn_input_mode '{tcnn_input_mode}'. "
        "Expected one of {'auto', 'uv2', 'xyz3'}."
    )


def _encode_student_inputs(
    hit_pos_t: torch.Tensor,
    ray_dir_t: torch.Tensor,
    nrm_t: torch.Tensor,
    *,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    shell_center_t: torch.Tensor,
    coords_dir: str,
    dir_space: str,
    tcnn_input_mode: str = "uv2",
):
    unit_dir = ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
    unit_nrm = nrm_t / (torch.norm(nrm_t, dim=-1, keepdim=True) + 1e-12)

    pos_norm = (hit_pos_t - bbox_min_t) / bbox_span_t
    pos_norm = torch.clamp(pos_norm, 0.0, 1.0)
    pos_norm = pos_norm * 2.0 - 1.0

    pos_student = (pos_norm * 0.5) + 0.5

    mode = str(tcnn_input_mode).lower()
    if mode == "uv2":
        normal_uv = map_directions_to_2D_torch(
            ray_dir=unit_nrm,
            coords_dir="spherical_full",
            is_dir_local=True,
        )
        dir_uv = map_world_dirs_to_uv_torch(
            ray_dir_world=unit_dir,
            coords_dir=coords_dir,
            dir_world_space=(dir_space == "world"),
            dir_frame_mode="mesh_normal",
            ray_pos_shell=hit_pos_t,
            shell_center=shell_center_t,
            normal_world=unit_nrm,
        )
        normal_student = (normal_uv * 0.5) + 0.5
        dir_student = (dir_uv * 0.5) + 0.5
    elif mode == "xyz3":
        if dir_space == "local":
            unit_dir = world_to_local_torch(unit_nrm, unit_dir)
        normal_student = torch.clamp((unit_nrm * 0.5) + 0.5, 0.0, 1.0)
        dir_student = torch.clamp((unit_dir * 0.5) + 0.5, 0.0, 1.0)
    else:
        raise ValueError(
            f"Unsupported tcnn_input_mode '{tcnn_input_mode}'. "
            "Expected one of {'uv2', 'xyz3'}."
        )

    return torch.cat([pos_student, normal_student, dir_student], dim=-1)


def _encode_student_inputs_posdir(
    hit_pos_t: torch.Tensor,
    ray_dir_t: torch.Tensor,
    nrm_t: torch.Tensor,
    *,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    dir_space: str,
):
    unit_dir = ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
    unit_nrm = nrm_t / (torch.norm(nrm_t, dim=-1, keepdim=True) + 1e-12)
    if dir_space == "local":
        unit_dir = world_to_local_torch(unit_nrm, unit_dir)

    pos_student = (hit_pos_t - bbox_min_t) / bbox_span_t
    pos_student = torch.clamp(pos_student, 0.0, 1.0)
    dir_student = (unit_dir * 0.5) + 0.5
    dir_student = torch.clamp(dir_student, 0.0, 1.0)
    return pos_student, dir_student


def _student_log_pred(
    *,
    net: torch.nn.Module,
    student_arch: str,
    normal_conditioning_mode: str,
    hit_pos_t: torch.Tensor,
    ray_dir_t: torch.Tensor,
    nrm_t: torch.Tensor,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    shell_center_t: torch.Tensor,
    coords_dir: str,
    dir_space: str,
    tcnn_input_mode: str = "uv2",
) -> torch.Tensor:
    normal_conditioning_mode = str(normal_conditioning_mode).lower()
    if normal_conditioning_mode not in {"use", "constant"}:
        raise ValueError(
            f"Unsupported normal_conditioning_mode '{normal_conditioning_mode}'. "
            "Expected one of {'use', 'constant'}."
        )

    if student_arch == "tcnn":
        net_input = _encode_student_inputs(
            hit_pos_t,
            ray_dir_t,
            nrm_t,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=shell_center_t,
            coords_dir=coords_dir,
            dir_space=dir_space,
            tcnn_input_mode=tcnn_input_mode,
        )
        return net(net_input)

    if student_arch == "torch_distill":
        if bool(getattr(net, "expects_normal_input", False)):
            normal_mode = str(getattr(net, "normal_input_mode", "uv2")).lower()
            if normal_mode == "xyz3":
                net_input = _encode_student_inputs(
                    hit_pos_t,
                    ray_dir_t,
                    nrm_t,
                    bbox_min_t=bbox_min_t,
                    bbox_span_t=bbox_span_t,
                    shell_center_t=shell_center_t,
                    coords_dir=coords_dir,
                    dir_space=dir_space,
                    tcnn_input_mode="xyz3",
                )
                pos_student = net_input[:, 0:3]
                normal_student = net_input[:, 3:6]
                dir_student = net_input[:, 6:9]
                if normal_conditioning_mode == "constant":
                    normal_student = torch.full_like(normal_student, 0.5)
                return net(pos_student, dir_student, normal_student)

            if normal_mode != "uv2":
                raise ValueError(
                    f"Unsupported torch_distill normal_input_mode '{normal_mode}'. "
                    "Expected one of {'uv2', 'xyz3'}."
                )

            net_input = _encode_student_inputs(
                hit_pos_t,
                ray_dir_t,
                nrm_t,
                bbox_min_t=bbox_min_t,
                bbox_span_t=bbox_span_t,
                shell_center_t=shell_center_t,
                coords_dir=coords_dir,
                dir_space=dir_space,
                tcnn_input_mode="uv2",
            )
            pos_student = net_input[:, 0:3]
            normal_student = net_input[:, 3:5]
            dir_student = net_input[:, 5:7]
            if normal_conditioning_mode == "constant":
                normal_student = torch.full_like(normal_student, 0.5)
            return net(pos_student, dir_student, normal_student)

        pos_student, dir_student = _encode_student_inputs_posdir(
            hit_pos_t,
            ray_dir_t,
            nrm_t,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            dir_space=dir_space,
        )
        return net(pos_student, dir_student)

    raise ValueError(f"Unsupported student_arch '{student_arch}'")


def _render_overfit_batch_views(
    *,
    step: int,
    output_dir: str,
    device: torch.device,
    net: torch.nn.Module,
    student_arch: str,
    normal_conditioning_mode: str,
    sphere_center_np: np.ndarray,
    sphere_radius: float,
    coords_dir: str,
    dir_space: str,
    tcnn_input_mode: str,
    bbox_min_np: np.ndarray | None,
    bbox_span_np: np.ndarray | None,
    num_views: int,
    height: int,
    width: int,
    ortho_scale: float,
    camera_radius: float | None,
    seed: int,
    batch_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    write_gt: bool = True,
):
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    hit_pos_np, ray_dir_np, normal_np, values_np = batch_data

    center = np.asarray(sphere_center_np, dtype=np.float32).reshape(3)
    radius = float(sphere_radius)
    if bbox_min_np is not None and bbox_span_np is not None:
        bbox_min = np.asarray(bbox_min_np, dtype=np.float32).reshape(3)
        bbox_span = np.asarray(bbox_span_np, dtype=np.float32).reshape(3)
    else:
        bbox_min = center - radius
        bbox_max = center + radius
        bbox_span = bbox_max - bbox_min
        bbox_span = np.where(bbox_span == 0, 1.0, bbox_span)

    if camera_radius is None:
        camera_radius = radius * 2.0
    camera_radius = float(camera_radius)

    hit_pos_t = torch.from_numpy(hit_pos_np).to(device=device, dtype=torch.float32)
    ray_dir_t = torch.from_numpy(ray_dir_np).to(device=device, dtype=torch.float32)
    nrm_t = torch.from_numpy(normal_np).to(device=device, dtype=torch.float32)

    bbox_min_t = torch.from_numpy(bbox_min).to(device=device, dtype=torch.float32)
    bbox_span_t = torch.from_numpy(bbox_span).to(device=device, dtype=torch.float32)
    center_t = torch.from_numpy(center).to(device=device, dtype=torch.float32)

    net.eval()
    with torch.no_grad():
        log_pred = _student_log_pred(
            net=net,
            student_arch=student_arch,
            normal_conditioning_mode=normal_conditioning_mode,
            hit_pos_t=hit_pos_t,
            ray_dir_t=ray_dir_t,
            nrm_t=nrm_t,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=center_t,
            coords_dir=coords_dir,
            dir_space=dir_space,
            tcnn_input_mode=tcnn_input_mode,
        )
        log_pred = log_pred.clamp(max=LOG_PRED_MAX)
        pred = torch.expm1(log_pred).clamp(min=0.0)
        pred_np = pred.detach().cpu().numpy().astype(np.float32)

    view_dirs = np.array(_fibonacci_sphere(int(num_views)), dtype=np.float32)
    view_dirs = view_dirs / (np.linalg.norm(view_dirs, axis=1, keepdims=True) + 1e-12)
    view_origins = center[None, :] + view_dirs * camera_radius

    images_pred = []
    images_gt = [] if write_gt else None

    ortho_width, ortho_height = _resolve_ortho_extents(radius, int(width), int(height), float(ortho_scale))
    shell_radius_sq = radius * radius

    for view_id in range(int(num_views)):
        origin = view_origins[view_id].astype(np.float32)
        target = center.astype(np.float32)
        forward, right, up = _build_camera_basis(origin, target)

        vec = hit_pos_np - origin.reshape(1, 3)
        depth = vec @ forward.reshape(3, 1)
        x = vec @ right.reshape(3, 1)
        y = vec @ up.reshape(3, 1)
        depth = depth.reshape(-1)
        x = x.reshape(-1)
        y = y.reshape(-1)

        in_front = depth > 0.0
        in_bounds = (np.abs(x) <= ortho_width * 0.5) & (np.abs(y) <= ortho_height * 0.5)
        in_sphere = (x * x + y * y) <= shell_radius_sq
        keep = in_front & in_bounds & in_sphere

        if not np.any(keep):
            images_pred.append(np.zeros((int(height), int(width), 3), dtype=np.float32))
            if images_gt is not None:
                images_gt.append(np.zeros((int(height), int(width), 3), dtype=np.float32))
            continue

        xk = x[keep]
        yk = y[keep]
        idx = np.where(keep)[0]

        u = (xk / ortho_width + 0.5) * float(width)
        v = (0.5 - yk / ortho_height) * float(height)
        px = np.floor(u).astype(np.int32)
        py = np.floor(v).astype(np.int32)

        valid = (px >= 0) & (px < int(width)) & (py >= 0) & (py < int(height))
        if not np.any(valid):
            images_pred.append(np.zeros((int(height), int(width), 3), dtype=np.float32))
            if images_gt is not None:
                images_gt.append(np.zeros((int(height), int(width), 3), dtype=np.float32))
            continue

        px = px[valid]
        py = py[valid]
        idx = idx[valid]

        pixel_idx = (py * int(width) + px).astype(np.int32)
        pred_img = np.zeros((int(height) * int(width), 3), dtype=np.float32)
        gt_img = np.zeros_like(pred_img) if images_gt is not None else None
        counts = np.zeros((int(height) * int(width),), dtype=np.int32)

        np.add.at(pred_img, pixel_idx, pred_np[idx])
        if gt_img is not None:
            np.add.at(gt_img, pixel_idx, values_np[idx])
        np.add.at(counts, pixel_idx, 1)
        nonzero = counts > 0
        pred_img[nonzero] /= counts[nonzero, None].astype(np.float32)
        if gt_img is not None:
            gt_img[nonzero] /= counts[nonzero, None].astype(np.float32)

        images_pred.append(pred_img.reshape(int(height), int(width), 3))
        if images_gt is not None:
            images_gt.append(gt_img.reshape(int(height), int(width), 3))

    rows, cols = _choose_grid_shape(len(images_pred))
    grid_pred = _make_image_grid(images_pred, rows, cols)
    pred_path = os.path.join(output_dir, f"overfit_pred_{int(num_views):02d}_{int(step):05d}.exr")
    save_exr(pred_path, grid_pred)
    if images_gt is not None:
        grid_gt = _make_image_grid(images_gt, rows, cols)
        gt_path = os.path.join(output_dir, f"overfit_gt_{int(num_views):02d}_{int(step):05d}.exr")
        save_exr(gt_path, grid_gt)
        return {"pred": pred_path, "gt": gt_path}
    return {"pred": pred_path}


def _render_overfit_combined(
    *,
    step: int,
    output_dir: str,
    device: torch.device,
    net: torch.nn.Module,
    student_arch: str,
    normal_conditioning_mode: str,
    sphere_center_np: np.ndarray,
    sphere_radius: float,
    coords_dir: str,
    dir_space: str,
    tcnn_input_mode: str,
    bbox_min_np: np.ndarray | None,
    bbox_span_np: np.ndarray | None,
    num_views: int,
    height: int,
    width: int,
    ortho_scale: float,
    camera_radius: float | None,
    seed: int,
    batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    write_gt: bool,
):
    if not batches:
        return []
    hit_pos = np.concatenate([b[0] for b in batches], axis=0)
    ray_dir = np.concatenate([b[1] for b in batches], axis=0)
    normal = np.concatenate([b[2] for b in batches], axis=0)
    values = np.concatenate([b[3] for b in batches], axis=0)
    combined = (hit_pos, ray_dir, normal, values)
    batch_out_dir = os.path.join(output_dir, "overfit_combined")
    return [
        _render_overfit_batch_views(
            step=step,
            output_dir=batch_out_dir,
            device=device,
            net=net,
            student_arch=student_arch,
            normal_conditioning_mode=normal_conditioning_mode,
            sphere_center_np=sphere_center_np,
            sphere_radius=sphere_radius,
            coords_dir=coords_dir,
            dir_space=dir_space,
            tcnn_input_mode=tcnn_input_mode,
            bbox_min_np=bbox_min_np,
            bbox_span_np=bbox_span_np,
            num_views=num_views,
            height=height,
            width=width,
            ortho_scale=ortho_scale,
            camera_radius=camera_radius,
            seed=seed,
            batch_data=combined,
            write_gt=write_gt,
        )
    ]


def _resolve_validation_bbox_tensors(
    *,
    center: np.ndarray,
    radius: float,
    bbox_min_np: np.ndarray | None,
    bbox_span_np: np.ndarray | None,
    device: torch.device,
):
    if bbox_min_np is not None and bbox_span_np is not None:
        bbox_min_t = torch.tensor(bbox_min_np, device=device, dtype=torch.float32)
        bbox_span_t = torch.tensor(bbox_span_np, device=device, dtype=torch.float32)
    else:
        bbox_min_t = torch.tensor(center - radius, device=device, dtype=torch.float32)
        bbox_max_t = torch.tensor(center + radius, device=device, dtype=torch.float32)
        bbox_span_t = bbox_max_t - bbox_min_t
        bbox_span_t = torch.where(bbox_span_t == 0, torch.ones_like(bbox_span_t), bbox_span_t)
    return bbox_min_t, bbox_span_t


def _build_validation_pixel_grids(height: int, width: int):
    px = (np.arange(int(width), dtype=np.float32) + 0.5) / float(width) - 0.5
    py = 0.5 - (np.arange(int(height), dtype=np.float32) + 0.5) / float(height)
    px_grid_local, py_grid_local = np.meshgrid(px, py)
    pixel_idx_grid = np.arange(int(height) * int(width), dtype=np.int32).reshape(int(height), int(width))
    return px_grid_local, py_grid_local, pixel_idx_grid


def _sample_validation_rays(
    *,
    origin: np.ndarray,
    forward: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    jitter_x: np.ndarray,
    jitter_y: np.ndarray,
    px_grid_local: np.ndarray,
    py_grid_local: np.ndarray,
    pixel_idx_grid: np.ndarray,
    ortho_width: float,
    ortho_height: float,
    shell_radius_sq: float,
):
    px_jitter = px_grid_local + jitter_x
    py_jitter = py_grid_local + jitter_y
    offset_x = px_jitter * float(ortho_width)
    offset_y = py_jitter * float(ortho_height)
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
    return origins_flat, dirs_flat, pixel_idx_flat


def _predict_validation_tiles(
    *,
    scene,
    device: torch.device,
    net: torch.nn.Module,
    student_arch: str,
    normal_conditioning_mode: str,
    center_t: torch.Tensor,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    coords_dir: str,
    dir_space: str,
    tcnn_input_mode: str,
    flip_dir: bool,
    origins_flat: np.ndarray,
    dirs_flat: np.ndarray,
    pixel_idx_flat: np.ndarray,
    ray_tile_size: int,
    num_pixels: int,
):
    total_rays = int(origins_flat.shape[0])
    tile = int(ray_tile_size) if int(ray_tile_size) > 0 else total_rays
    img_flat = np.zeros((int(num_pixels), 3), dtype=np.float32)

    for start in range(0, total_rays, tile):
        end = min(total_rays, start + tile)
        origins_tile = origins_flat[start:end]
        dirs_tile = dirs_flat[start:end]
        pixel_tile = pixel_idx_flat[start:end]

        rays = mi.Ray3f(mi.Point3f(origins_tile.T), mi.Vector3f(dirs_tile.T))
        si = scene.ray_intersect(rays)
        hit_mask = np.array(si.is_valid(), dtype=bool)
        if not np.any(hit_mask):
            continue

        hit_pos = np.array(si.p).T.astype(np.float32)
        hit_nrm = np.array(si.n).T.astype(np.float32)

        hit_pos = hit_pos[hit_mask]
        hit_nrm = hit_nrm[hit_mask]
        ray_dir = dirs_tile[hit_mask]
        if flip_dir:
            ray_dir = -ray_dir
        pixel_keep = pixel_tile[hit_mask]

        hit_pos_t = torch.from_numpy(hit_pos).to(device=device, dtype=torch.float32)
        ray_dir_t = torch.from_numpy(ray_dir).to(device=device, dtype=torch.float32)
        nrm_t = torch.from_numpy(hit_nrm).to(device=device, dtype=torch.float32)

        log_pred = _student_log_pred(
            net=net,
            student_arch=student_arch,
            normal_conditioning_mode=normal_conditioning_mode,
            hit_pos_t=hit_pos_t,
            ray_dir_t=ray_dir_t,
            nrm_t=nrm_t,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=center_t,
            coords_dir=coords_dir,
            dir_space=dir_space,
            tcnn_input_mode=tcnn_input_mode,
        )
        log_pred = log_pred.clamp(max=LOG_PRED_MAX)
        pred = torch.expm1(log_pred).clamp(min=0.0)
        pred_np = pred.detach().cpu().numpy().astype(np.float32)
        img_flat[pixel_keep] = pred_np

    return img_flat


def _render_fibonacci_validation_student(
    *,
    step: int,
    output_dir: str,
    scene,
    device: torch.device,
    net: torch.nn.Module,
    student_arch: str,
    normal_conditioning_mode: str,
    sphere_center_np: np.ndarray,
    sphere_radius: float,
    dir_space: str,
    coords_dir: str,
    tcnn_input_mode: str,
    flip_dir: bool,
    num_views: int,
    height: int,
    width: int,
    ortho_scale: float,
    camera_radius: float | None,
    ray_tile_size: int,
    spp: int,
    seed: int,
    use_step_seed: bool,
    bbox_min_np: np.ndarray | None,
    bbox_span_np: np.ndarray | None,
):
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    center = np.asarray(sphere_center_np, dtype=np.float32).reshape(3)
    radius = float(sphere_radius)
    bbox_min_t, bbox_span_t = _resolve_validation_bbox_tensors(
        center=center,
        radius=radius,
        bbox_min_np=bbox_min_np,
        bbox_span_np=bbox_span_np,
        device=device,
    )
    if camera_radius is None:
        camera_radius = radius * 2.0
    camera_radius = float(camera_radius)

    view_dirs = np.array(_fibonacci_sphere(int(num_views)), dtype=np.float32)
    view_dirs = view_dirs / (np.linalg.norm(view_dirs, axis=1, keepdims=True) + 1e-12)
    view_origins = center[None, :] + view_dirs * camera_radius

    height = int(height)
    width = int(width)
    spp_samples = max(int(spp), 1)
    num_pixels = height * width
    px_grid_local, py_grid_local, pixel_idx_grid = _build_validation_pixel_grids(height, width)
    ortho_width, ortho_height = _resolve_ortho_extents(radius, width, height, float(ortho_scale))
    shell_radius_sq = radius * radius
    images = []
    rng_seed = int(seed) + int(step) if bool(use_step_seed) else int(seed)
    rng = np.random.default_rng(rng_seed)
    center_t = torch.from_numpy(center).to(device=device, dtype=torch.float32)

    net.eval()
    with torch.no_grad():
        for view_id in range(int(num_views)):
            origin = view_origins[view_id].astype(np.float32)
            target = center.astype(np.float32)
            forward, right, up = _build_camera_basis(origin, target)

            img_accum = np.zeros((num_pixels, 3), dtype=np.float32)
            for spp_idx in range(spp_samples):
                if spp_idx == 0:
                    jitter_x = np.zeros((height, width), dtype=np.float32)
                    jitter_y = np.zeros((height, width), dtype=np.float32)
                else:
                    jitter_x = (rng.random((height, width)).astype(np.float32) - 0.5) / float(width)
                    jitter_y = (rng.random((height, width)).astype(np.float32) - 0.5) / float(height)

                origins_flat, dirs_flat, pixel_idx_flat = _sample_validation_rays(
                    origin=origin,
                    forward=forward,
                    right=right,
                    up=up,
                    jitter_x=jitter_x,
                    jitter_y=jitter_y,
                    px_grid_local=px_grid_local,
                    py_grid_local=py_grid_local,
                    pixel_idx_grid=pixel_idx_grid,
                    ortho_width=ortho_width,
                    ortho_height=ortho_height,
                    shell_radius_sq=shell_radius_sq,
                )

                img_flat = _predict_validation_tiles(
                    scene=scene,
                    device=device,
                    net=net,
                    student_arch=student_arch,
                    normal_conditioning_mode=normal_conditioning_mode,
                    center_t=center_t,
                    bbox_min_t=bbox_min_t,
                    bbox_span_t=bbox_span_t,
                    coords_dir=coords_dir,
                    dir_space=dir_space,
                    tcnn_input_mode=tcnn_input_mode,
                    flip_dir=flip_dir,
                    origins_flat=origins_flat,
                    dirs_flat=dirs_flat,
                    pixel_idx_flat=pixel_idx_flat,
                    ray_tile_size=ray_tile_size,
                    num_pixels=num_pixels,
                )
                img_accum += img_flat

            img_accum /= float(spp_samples)
            images.append(img_accum.reshape(height, width, 3))

    rows, cols = _choose_grid_shape(len(images))
    grid = _make_image_grid(images, rows, cols)
    out_path = os.path.join(
        output_dir, f"validation_fibonacci_student_{int(num_views):02d}_{int(step):05d}.exr"
    )
    save_exr(out_path, grid)
    return out_path


def _parse_args():
    parser = argparse.ArgumentParser(description="Minimal PyTorch distillation with normal conditioning (random-batch H5).")
    parser.add_argument(
        "--data_path",
        type=str,
        nargs="+",
        default=None,
        help="One or more H5 paths (random-batch layout). Required if --data_path_glob is not provided.",
    )
    parser.add_argument(
        "--data_path_glob",
        type=str,
        default=None,
        help="Glob for shard paths (e.g. 'data/distill/foo.rank*.h5'). Required if --data_path is not provided.",
    )
    parser.add_argument("--teacher_experiment_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--distill_subdir", type=str, default="distill_mesh")
    parser.add_argument("--iterations", type=int, default=100001)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--prodigy_lr", type=float, default=1.0)
    parser.add_argument("--optimizer", choices=["adam", "adamw", "prodigy", "lion"], default="prodigy")
    parser.add_argument("--value_key", type=str, default="radiance")
    parser.add_argument(
        "--radiance_scale",
        type=float,
        default=1.0,
        help="Multiplier applied to H5 target values before log1p loss.",
    )
    parser.add_argument(
        "--student_arch",
        choices=["tcnn", "torch_distill"],
        default="tcnn",
        help="Student architecture: 7D TCNN (pos+normal+dir) or TorchDistillNetwork (pos+dir).",
    )
    parser.add_argument(
        "--coords_dir",
        type=str,
        default=None,
        help="Direction UV mapping (e.g. spherical, spherical_full, disk_lambert, disk_orthographic).",
    )
    parser.add_argument(
        "--tcnn_config",
        type=str,
        default=None,
        help="Path to a JSON file with tcnn encoding_config and network_config.",
    )
    parser.add_argument(
        "--tcnn_input_mode",
        choices=["auto", "uv2", "xyz3"],
        default="auto",
        help=(
            "TCNN input layout: 'uv2' -> pos(3)+normal_uv(2)+dir_uv(2)=7D, "
            "'xyz3' -> pos(3)+normal_xyz(3)+dir_xyz(3)=9D. "
            "'auto' infers from tcnn config input dimensionality."
        ),
    )
    parser.add_argument(
        "--tcnn_input_dim",
        type=int,
        default=None,
        help="Optional manual override for TCNN input dim (e.g. 7 or 9).",
    )
    parser.add_argument(
        "--encoding",
        choices=[
            "hashgrid",
            "sin",
            "hashpos_sindir",
            "densegrid_7d_oneblob",
            "densegrid_7d_onblob",
            "densegrid_onblob_7d",
            "densegrid_oneblob_7d",
            "appearance_7d",
            "appearance_9d",
        ],
        default="hashgrid",
    )
    parser.add_argument("--n_levels", type=int, default=8)
    parser.add_argument("--n_features", type=int, default=4)
    parser.add_argument("--pos_octaves", type=int, default=10)
    parser.add_argument("--dir_octaves", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=5)
    parser.add_argument(
        "--normal_conditioning_mode",
        choices=["use", "constant"],
        default="use",
        help=(
            "For normal-aware torch_distill modes (e.g. densegrid_7d_oneblob): "
            "'use' passes encoded normals, 'constant' uses a fixed neutral normal encoding for A/B tests."
        ),
    )
    parser.add_argument("--dir_space", choices=["world", "local"], default=None)
    parser.add_argument("--save_every", type=int, default=5000)
    parser.add_argument("--validation_fibonacci_views", type=int, default=9)
    parser.add_argument("--validation_every", type=int, default=1000)
    parser.add_argument("--validation_height", type=int, default=256)
    parser.add_argument("--validation_width", type=int, default=256)
    parser.add_argument("--validation_ortho_scale", type=float, default=1.05)
    parser.add_argument("--validation_camera_radius", type=float, default=None)
    parser.add_argument("--validation_ray_tile_size", type=int, default=65536)
    parser.add_argument("--validation_spp", type=int, default=32)
    parser.add_argument("--validation_seed", type=int, default=0)
    parser.add_argument(
        "--validation_flip_dir",
        action="store_true",
        help="Flip camera ray directions for validation (use -ray_dir).",
    )
    parser.add_argument(
        "--validation_use_step_seed",
        action="store_true",
        help="Use validation RNG seed as (validation_seed + step). Default is deterministic (validation_seed only).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument(
        "--overfit_batches",
        type=int,
        default=0,
        help="If >0, cache this many batches and cycle through them for training (overfit sanity check).",
    )
    parser.add_argument("--overfit_seed", type=int, default=0)
    parser.add_argument("--lr_schedule", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--min_lr_ratio", type=float, default=0.01)
    parser.add_argument("--grad_clip_norm", type=float, default=2.0)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument(
        "--ema_for_validation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If EMA is enabled, use EMA weights for validation renders.",
    )
    parser.add_argument(
        "--ema_for_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If EMA is enabled, write checkpoints with EMA weights.",
    )
    args = parser.parse_args()
    if not args.data_path and not args.data_path_glob:
        parser.error("One of --data_path or --data_path_glob is required.")
    if float(args.radiance_scale) < 0.0:
        parser.error("--radiance_scale must be >= 0.")
    return args


def _resolve_data_paths(args) -> list[str]:
    path_specs: list[str] = []
    if args.data_path:
        path_specs.extend(args.data_path)
    if args.data_path_glob:
        path_specs.append(args.data_path_glob)
    if not path_specs:
        raise ValueError("One of --data_path or --data_path_glob is required.")

    resolved: list[str] = []
    for spec in path_specs:
        resolved.extend(resolve_h5_paths(spec))

    deduped: list[str] = []
    seen: set[str] = set()
    for path in resolved:
        abs_path = os.path.abspath(path)
        if abs_path in seen:
            continue
        seen.add(abs_path)
        deduped.append(abs_path)
    if not deduped:
        raise ValueError("No H5 files resolved from --data_path/--data_path_glob.")
    return deduped


def _create_optimizer(model, args):
    lr = args.lr
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=5e-4,
            amsgrad=True,
        )
    elif args.optimizer == "prodigy":
        from prodigyopt import Prodigy

        lr = float(args.prodigy_lr)
        optimizer = Prodigy(model.parameters(), lr=lr, safeguard_warmup=True, use_bias_correction=True, weight_decay=0.01)
    elif args.optimizer == "lion":
        from lion_pytorch import Lion

        lr = lr / 3.0
        weight_decay = 5e-4 * 3.0
        optimizer = Lion(model.parameters(), lr=lr, weight_decay=weight_decay, use_triton=False)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return optimizer, lr


def _create_scheduler_config(args) -> dict:
    mode = str(getattr(args, "lr_schedule", "none")).lower()
    if mode not in {"none", "cosine"}:
        raise ValueError(f"Unsupported --lr_schedule '{args.lr_schedule}'. Expected one of {{'none', 'cosine'}}.")
    warmup_steps = max(0, int(getattr(args, "lr_warmup_steps", 0)))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1))
    min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)
    return {
        "mode": mode,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
    }


def _lr_scale_at_step(step: int, total_steps: int, scheduler_cfg: dict) -> float:
    mode = str(scheduler_cfg.get("mode", "none")).lower()
    warmup_steps = int(scheduler_cfg.get("warmup_steps", 0))
    min_lr_ratio = float(scheduler_cfg.get("min_lr_ratio", 0.1))
    if mode == "none":
        if warmup_steps <= 0:
            return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-8, float(step + 1) / float(warmup_steps))
    if mode == "none":
        return 1.0
    if mode == "cosine":
        decay_steps = max(1, int(total_steps) - warmup_steps)
        t = min(max(step - warmup_steps, 0), decay_steps)
        frac = float(t) / float(decay_steps)
        cosine = 0.5 * (1.0 + np.cos(np.pi * frac))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
    return 1.0


def _set_optimizer_lr(optimizer, lr_value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr_value)


def _clone_state_dict(state_dict: dict) -> dict:
    cloned = {}
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            cloned[key] = value.detach().clone()
        else:
            cloned[key] = value
    return cloned


def _init_ema_state(net: torch.nn.Module, ema_decay: float) -> dict | None:
    decay = float(ema_decay)
    if not (0.0 < decay < 1.0):
        return None
    return _clone_state_dict(net.state_dict())


def _update_ema_state(net: torch.nn.Module, ema_state: dict | None, ema_decay: float) -> None:
    if ema_state is None:
        return
    decay = float(ema_decay)
    if not (0.0 < decay < 1.0):
        return
    with torch.no_grad():
        current = net.state_dict()
        for key, cur in current.items():
            ema = ema_state.get(key, None)
            if ema is None:
                ema_state[key] = cur.detach().clone() if torch.is_tensor(cur) else cur
                continue
            if torch.is_tensor(cur) and torch.is_tensor(ema) and torch.is_floating_point(cur):
                ema.mul_(decay).add_(cur.detach(), alpha=(1.0 - decay))
            elif torch.is_tensor(cur):
                ema_state[key] = cur.detach().clone()
            else:
                ema_state[key] = cur


@contextmanager
def _use_state_dict_temporarily(net: torch.nn.Module, state_dict: dict | None):
    if state_dict is None:
        yield
        return
    original_state = _clone_state_dict(net.state_dict())
    net.load_state_dict(state_dict, strict=True)
    try:
        yield
    finally:
        net.load_state_dict(original_state, strict=True)


def _build_checkpoint_meta(
    args,
    coords_dir: str,
    *,
    tcnn_input_mode: str | None = None,
    tcnn_input_dim: int | None = None,
) -> dict:
    meta = {
        "student_arch": args.student_arch,
        "value_key": args.value_key,
        "radiance_scale": float(args.radiance_scale),
        "dir_space": args.dir_space,
        "coords_dir": coords_dir,
    }
    if args.student_arch == "tcnn":
        meta["tcnn_config"] = args.tcnn_config
        if tcnn_input_mode is not None:
            meta["tcnn_input_mode"] = str(tcnn_input_mode)
        if tcnn_input_dim is not None:
            meta["tcnn_input_dim"] = int(tcnn_input_dim)
    else:
        meta.update(
            {
                "encoding": args.encoding,
                "n_levels": int(args.n_levels),
                "n_features": int(args.n_features),
                "pos_octaves": int(args.pos_octaves),
                "dir_octaves": int(args.dir_octaves),
                "hidden_dim": int(args.hidden_dim),
                "n_layers": int(args.n_layers),
                "normal_conditioning_mode": str(args.normal_conditioning_mode),
            }
        )
    return meta


def _prepare_runtime(args):
    if args.output_dir is None:
        args.output_dir = os.path.join(args.teacher_experiment_dir, args.distill_subdir)
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = _setup_training_log(args.output_dir)
    print(f"[Log] Mirroring console output to {log_path}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    return device


def _load_validation_scene(args):
    if int(args.validation_fibonacci_views) <= 0:
        return None
    cfg_path = os.path.join(args.teacher_experiment_dir, "config.yaml")
    cfg = load_yaml(cfg_path)
    xml_file = cfg.get("xml_file") if isinstance(cfg, dict) else None
    if not xml_file:
        raise ValueError(f"xml_file not found in {cfg_path}")
    print(f"[Validation] Loading scene from: {xml_file}")
    return mi.load_file(xml_file)


def _resolve_coords_dir(data_paths: list[str], requested_coords_dir: str | None):
    coords_dir = requested_coords_dir
    h5_dir_space = None
    if coords_dir is None:
        try:
            import h5py

            with h5py.File(data_paths[0], "r") as h5:
                coords_dir = h5.attrs.get("coords_dir", None)
                h5_dir_space = h5.attrs.get("dir_space", None)
        except Exception:
            coords_dir = None
    if coords_dir is None:
        coords_dir = "spherical"
    return coords_dir, h5_dir_space


def _resolve_batch_size(args, sampler) -> int:
    batch_size = args.batch_size if args.batch_size is not None else sampler.batch_size
    if int(batch_size) != int(sampler.batch_size):
        raise ValueError(
            f"random_batches expects --batch_size to match file batch_size={sampler.batch_size} "
            f"(got {batch_size})."
        )
    return int(batch_size)


def _build_bbox_tensors(sampler, device: torch.device):
    shell_center_t = torch.tensor(sampler.sphere_center, device=device, dtype=torch.float32)
    shell_radius_t = torch.tensor(float(sampler.sphere_radius), device=device, dtype=torch.float32)
    bbox_min_t = shell_center_t - shell_radius_t
    bbox_max_t = shell_center_t + shell_radius_t
    bbox_span_t = bbox_max_t - bbox_min_t
    bbox_span_t = torch.where(bbox_span_t == 0, torch.ones_like(bbox_span_t), bbox_span_t)
    return shell_center_t, bbox_min_t, bbox_span_t


def _build_overfit_cache(args, sampler, batch_size: int):
    overfit_batches = int(args.overfit_batches)
    if overfit_batches <= 0:
        return None
    rng = np.random.default_rng(int(args.overfit_seed))
    overfit_cache = [sampler.sample(batch_size) for _ in range(overfit_batches)]
    rng.shuffle(overfit_cache)
    print(f"[Overfit] Cached {len(overfit_cache)} batch(es) for cycling.")
    print("[Overfit] Note: GT overfit views visualize random-direction samples, not camera-direction GT.")
    return overfit_cache


def _build_data_order(args, sampler, overfit_cache):
    if overfit_cache is not None:
        return None, 0, None

    data_total_batches = int(sampler.total_batches)
    if data_total_batches <= 0:
        raise RuntimeError("Dataset contains no batches.")
    data_order = np.arange(data_total_batches, dtype=np.int64)
    shuffle_rng = np.random.default_rng(int(args.seed))
    shuffle_rng.shuffle(data_order)
    print(f"[Data] Shuffling batch order each epoch (total_batches={data_total_batches}).")
    return data_order, data_total_batches, shuffle_rng


def _build_student_model(args, device: torch.device):
    if args.student_arch == "tcnn":
        if not args.tcnn_config:
            raise ValueError("--tcnn_config is required when --student_arch=tcnn.")
        with open(args.tcnn_config, "r", encoding="utf-8") as f:
            tcnn_cfg = json.load(f)
        inferred_input_dim = _infer_tcnn_input_dim(tcnn_cfg)
        tcnn_input_dim = int(args.tcnn_input_dim) if args.tcnn_input_dim is not None else inferred_input_dim
        if tcnn_input_dim is None:
            tcnn_input_dim = 7
            print(
                "[Warn] Could not infer TCNN input dim from config; defaulting to 7. "
                "Set --tcnn_input_dim explicitly if needed."
            )
        tcnn_input_mode = _resolve_tcnn_input_mode(args.tcnn_input_mode, int(tcnn_input_dim))
        net = TorchDistillTCNN(
            tcnn_config=tcnn_cfg,
            input_dim=int(tcnn_input_dim),
            output_dim=3,
        ).to(device)
        return net, tcnn_input_mode, tcnn_input_dim

    if args.student_arch == "torch_distill":
        tcnn_input_mode = "uv2"
        tcnn_input_dim = None
        net = TorchDistillNetwork(
            encoding=args.encoding,
            n_levels=args.n_levels,
            n_features=args.n_features,
            pos_octaves=args.pos_octaves,
            dir_octaves=args.dir_octaves,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
        ).to(device)
        if str(args.encoding).lower() in {
            "densegrid_7d_oneblob",
            "densegrid_7d_onblob",
            "densegrid_onblob_7d",
            "densegrid_oneblob_7d",
            "appearance_7d",
            "appearance_9d",
        }:
            if str(args.encoding).lower() == "appearance_9d":
                print(
                    "[Student] appearance_9d uses fixed 9D DenseGrid+SH+SH encodings "
                    "(matching configs/distill/appearance_net_9d.json) with a PyTorch MLP head."
                )
            else:
                print(
                    "[Student] densegrid_7d_oneblob uses fixed 7D DenseGrid+OneBlob encodings "
                    "(matching configs/distill/appearance_net_7d.json) with a PyTorch MLP head."
                )
            print(f"[Student] normal_conditioning_mode={args.normal_conditioning_mode}")
        if not bool(getattr(net, "expects_normal_input", False)):
            print("[Warn] --student_arch=torch_distill uses position+direction only (normals are not used).")
        return net, tcnn_input_mode, tcnn_input_dim

    raise ValueError(f"Unsupported student_arch '{args.student_arch}'")


def _maybe_resume(args, net: torch.nn.Module, device: torch.device):
    if not args.resume_ckpt:
        return
    ckpt = torch.load(args.resume_ckpt, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    net.load_state_dict(state_dict, strict=True)
    print(f"[Resume] Loaded checkpoint from {args.resume_ckpt}")


def _print_training_info(args, *, batch_size: int, lr: float, tcnn_input_mode: str, tcnn_input_dim: int | None):
    if args.student_arch == "tcnn":
        print(
            f"[Student] arch={args.student_arch}, tcnn_config={args.tcnn_config}, "
            f"input_dim={tcnn_input_dim}, input_mode={tcnn_input_mode}"
        )
    else:
        print(
            f"[Student] arch={args.student_arch}, encoding={args.encoding}, "
            f"hidden_dim={args.hidden_dim}, layers={args.n_layers}"
        )
    print(f"[Train] iterations={args.iterations}, batch_size={batch_size}, lr={lr}, optimizer={args.optimizer}")
    print(f"[Loss] mode=log_mse, radiance_scale={float(args.radiance_scale):.6g}")
    print(
        f"[Stability] lr_schedule={args.lr_schedule}, warmup_steps={args.lr_warmup_steps}, "
        f"min_lr_ratio={args.min_lr_ratio}, grad_clip_norm={args.grad_clip_norm}, ema_decay={args.ema_decay}"
    )


def _resolve_epoch_len(args) -> int:
    if int(args.validation_fibonacci_views) > 0 and int(args.validation_every) > 0:
        epoch_len = int(args.validation_every)
    elif int(args.save_every) > 0:
        epoch_len = int(args.save_every)
    else:
        epoch_len = int(args.iterations)
    return max(1, epoch_len)


def _select_batch(step: int, *, overfit_cache, sampler, batch_size: int, data_order, data_total_batches: int, shuffle_rng):
    if overfit_cache is not None:
        return overfit_cache[step % len(overfit_cache)]

    if data_order is None:
        return sampler.sample(batch_size)

    if step > 0 and data_total_batches > 0 and (step % data_total_batches) == 0:
        shuffle_rng.shuffle(data_order)
        print(f"[Data] Shuffled batch order for epoch {step // data_total_batches}.")
    batch_idx = int(data_order[step % data_total_batches])
    return sampler.get_batch_by_index(batch_idx)


def _to_training_tensors(batch, *, device: torch.device):
    if len(batch) == 5:
        hit_pos_np, ray_dir_np, normal_np, values_np, weights_np = batch
    else:
        hit_pos_np, ray_dir_np, normal_np, values_np = batch
        weights_np = np.ones((values_np.shape[0],), dtype=np.float32)

    hit_pos = torch.from_numpy(hit_pos_np).to(device=device, dtype=torch.float32)
    ray_dir = torch.from_numpy(ray_dir_np).to(device=device, dtype=torch.float32)
    normal = torch.from_numpy(normal_np).to(device=device, dtype=torch.float32)
    gt_values = torch.from_numpy(values_np).to(device=device, dtype=torch.float32)
    weights = torch.from_numpy(weights_np).to(device=device, dtype=torch.float32)
    return hit_pos, ray_dir, normal, gt_values, weights


def _run_validation_if_needed(
    *,
    step: int,
    args,
    validation_scene,
    device: torch.device,
    net: torch.nn.Module,
    sampler,
    overfit_cache,
    coords_dir: str,
    tcnn_input_mode: str,
    ema_state: dict | None,
    use_ema_for_validation: bool,
):
    if args.validation_fibonacci_views <= 0 or int(args.validation_every) <= 0:
        return
    if step % int(args.validation_every) != 0:
        return
    eval_ctx = (
        _use_state_dict_temporarily(net, ema_state)
        if bool(use_ema_for_validation) and ema_state is not None
        else nullcontext()
    )
    with eval_ctx:
        _render_fibonacci_validation_student(
            step=step,
            output_dir=args.output_dir,
            scene=validation_scene,
            device=device,
            net=net,
            student_arch=args.student_arch,
            normal_conditioning_mode=args.normal_conditioning_mode,
            sphere_center_np=sampler.sphere_center,
            sphere_radius=sampler.sphere_radius,
            dir_space=args.dir_space,
            coords_dir=coords_dir,
            tcnn_input_mode=tcnn_input_mode,
            flip_dir=bool(args.validation_flip_dir),
            num_views=int(args.validation_fibonacci_views),
            height=int(args.validation_height),
            width=int(args.validation_width),
            ortho_scale=float(args.validation_ortho_scale),
            camera_radius=args.validation_camera_radius,
            ray_tile_size=int(args.validation_ray_tile_size),
            spp=int(args.validation_spp),
            seed=int(args.validation_seed),
            use_step_seed=bool(args.validation_use_step_seed),
            bbox_min_np=None,
            bbox_span_np=None,
        )
        if overfit_cache is not None:
            render_gt_once = (step == 0)
            _render_overfit_combined(
                step=step,
                output_dir=args.output_dir,
                device=device,
                net=net,
                student_arch=args.student_arch,
                normal_conditioning_mode=args.normal_conditioning_mode,
                sphere_center_np=sampler.sphere_center,
                sphere_radius=sampler.sphere_radius,
                coords_dir=coords_dir,
                dir_space=args.dir_space,
                tcnn_input_mode=tcnn_input_mode,
                bbox_min_np=None,
                bbox_span_np=None,
                num_views=int(args.validation_fibonacci_views),
                height=int(args.validation_height),
                width=int(args.validation_width),
                ortho_scale=float(args.validation_ortho_scale),
                camera_radius=args.validation_camera_radius,
                seed=int(args.validation_seed),
                batches=overfit_cache,
                write_gt=render_gt_once,
            )


def _save_checkpoint(
    *,
    path: str,
    net: torch.nn.Module,
    args,
    coords_dir: str,
    tcnn_input_mode: str | None,
    tcnn_input_dim: int | None,
    state_dict_override: dict | None = None,
):
    ckpt = {
        "state_dict": state_dict_override if state_dict_override is not None else net.state_dict(),
        "meta": _build_checkpoint_meta(
            args,
            coords_dir,
            tcnn_input_mode=tcnn_input_mode,
            tcnn_input_dim=tcnn_input_dim,
        ),
    }
    torch.save(ckpt, path)


def main():
    args = _parse_args()
    device = _prepare_runtime(args)
    validation_scene = _load_validation_scene(args)

    data_paths = _resolve_data_paths(args)
    print(f"[Data] Resolved {len(data_paths)} H5 shard(s).")
    sampler = H5RandomBatchSamplerMesh(data_paths, value_key=args.value_key)

    coords_dir, h5_dir_space = _resolve_coords_dir(data_paths, args.coords_dir)
    print(f"[Dirs] coords_dir={coords_dir}, dir_space={args.dir_space}")
    if h5_dir_space is not None and str(h5_dir_space) != str(args.dir_space):
        print(
            f"[Warn] H5 dir_space={h5_dir_space} differs from --dir_space={args.dir_space}. "
            "Directional encoding may be inconsistent."
        )

    batch_size = _resolve_batch_size(args, sampler)
    shell_center_t, bbox_min_t, bbox_span_t = _build_bbox_tensors(sampler, device)
    overfit_cache = _build_overfit_cache(args, sampler, batch_size)
    data_order, data_total_batches, shuffle_rng = _build_data_order(args, sampler, overfit_cache)
    net, tcnn_input_mode, tcnn_input_dim = _build_student_model(args, device)
    _maybe_resume(args, net, device)
    opt, lr = _create_optimizer(net, args)
    scheduler_cfg = _create_scheduler_config(args)
    ema_state = _init_ema_state(net, float(args.ema_decay))
    if ema_state is not None:
        print(
            f"[EMA] Enabled with decay={float(args.ema_decay):.6f} "
            f"(validation={bool(args.ema_for_validation)}, checkpoint={bool(args.ema_for_checkpoint)})"
        )
    _print_training_info(
        args,
        batch_size=batch_size,
        lr=lr,
        tcnn_input_mode=tcnn_input_mode,
        tcnn_input_dim=tcnn_input_dim,
    )

    net.train()
    epoch_len = _resolve_epoch_len(args)
    epoch_loss_sum = 0.0
    epoch_steps = 0

    tqdm_stream = getattr(sys.stderr, "_primary", sys.stderr)
    pbar = tqdm(range(args.iterations), desc="Distilling", unit="iter", file=tqdm_stream)
    epoch_idx = 0
    for step in pbar:
        lr_scale = _lr_scale_at_step(step, int(args.iterations), scheduler_cfg)
        current_lr = float(lr) * float(lr_scale)
        _set_optimizer_lr(opt, current_lr)
        batch = _select_batch(
            step,
            overfit_cache=overfit_cache,
            sampler=sampler,
            batch_size=batch_size,
            data_order=data_order,
            data_total_batches=data_total_batches,
            shuffle_rng=shuffle_rng,
        )
        hit_pos, ray_dir, normal, gt_values, weights = _to_training_tensors(batch, device=device)

        log_pred = _student_log_pred(
            net=net,
            student_arch=args.student_arch,
            normal_conditioning_mode=args.normal_conditioning_mode,
            hit_pos_t=hit_pos,
            ray_dir_t=ray_dir,
            nrm_t=normal,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=shell_center_t,
            coords_dir=coords_dir,
            dir_space=args.dir_space,
            tcnn_input_mode=tcnn_input_mode,
        )
        gt_values_scaled = gt_values * float(args.radiance_scale)
        log_gt = torch.log1p(gt_values_scaled)
        sq_err = (log_pred - log_gt).pow(2)
        weights = weights.view(-1, 1)
        loss = torch.sum(sq_err * weights) / torch.sum(weights).clamp(min=1e-12)

        opt.zero_grad()
        loss.backward()
        grad_norm = None
        if float(args.grad_clip_norm) > 0.0:
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float(args.grad_clip_norm))
        opt.step()
        _update_ema_state(net, ema_state, float(args.ema_decay))

        epoch_loss_sum += loss.item()
        epoch_steps += 1
        epoch_avg = epoch_loss_sum / max(epoch_steps, 1)
        postfix = {"loss": f"{loss.item():.6f}", "epoch_avg": f"{epoch_avg:.6f}", "lr": f"{current_lr:.3e}"}
        if grad_norm is not None:
            grad_norm_val = float(grad_norm)
            if np.isfinite(grad_norm_val):
                postfix["gclip"] = f"{grad_norm_val:.3f}"
        pbar.set_postfix(postfix)

        if (step + 1) % epoch_len == 0:
            epoch_idx += 1
            grad_text = ""
            if grad_norm is not None:
                grad_norm_val = float(grad_norm)
                if np.isfinite(grad_norm_val):
                    grad_text = f", gclip={grad_norm_val:.3f}"
            _append_training_log_line(
                f"[Epoch {epoch_idx}] step={step + 1}/{int(args.iterations)}, "
                f"avg_loss={epoch_avg:.6f}, last_loss={loss.item():.6f}, lr={current_lr:.3e}{grad_text}"
            )
            epoch_loss_sum = 0.0
            epoch_steps = 0

        _run_validation_if_needed(
            step=step,
            args=args,
            validation_scene=validation_scene,
            device=device,
            net=net,
            sampler=sampler,
            overfit_cache=overfit_cache,
            coords_dir=coords_dir,
            tcnn_input_mode=tcnn_input_mode,
            ema_state=ema_state,
            use_ema_for_validation=bool(args.ema_for_validation),
        )

        if args.save_every > 0 and step > 0 and step % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"distilled_model_torch_normals_step_{step:05d}.pt")
            ckpt_state = (
                ema_state
                if (ema_state is not None and bool(args.ema_for_checkpoint))
                else None
            )
            _save_checkpoint(
                path=ckpt_path,
                net=net,
                args=args,
                coords_dir=coords_dir,
                tcnn_input_mode=tcnn_input_mode,
                tcnn_input_dim=tcnn_input_dim,
                state_dict_override=ckpt_state,
            )
            if ckpt_state is not None:
                print(f"[Checkpoint] Saved EMA checkpoint to {ckpt_path}")
            else:
                print(f"[Checkpoint] Saved to {ckpt_path}")

    if epoch_steps > 0:
        epoch_idx += 1
        trailing_avg = epoch_loss_sum / max(epoch_steps, 1)
        _append_training_log_line(
            f"[Epoch {epoch_idx}] step={int(args.iterations)}/{int(args.iterations)}, "
            f"avg_loss={trailing_avg:.6f}, last_loss={loss.item():.6f}, lr={current_lr:.3e}"
        )

    if hasattr(sampler, "close"):
        sampler.close()

    ckpt_path = os.path.join(args.output_dir, "distilled_model_torch_normals.pt")
    final_ckpt_state = (
        ema_state
        if (ema_state is not None and bool(args.ema_for_checkpoint))
        else None
    )
    _save_checkpoint(
        path=ckpt_path,
        net=net,
        args=args,
        coords_dir=coords_dir,
        tcnn_input_mode=tcnn_input_mode,
        tcnn_input_dim=tcnn_input_dim,
        state_dict_override=final_ckpt_state,
    )
    if final_ckpt_state is not None:
        print(f"[Done] Saved EMA PyTorch checkpoint to {ckpt_path}")
    else:
        print(f"[Done] Saved PyTorch checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
