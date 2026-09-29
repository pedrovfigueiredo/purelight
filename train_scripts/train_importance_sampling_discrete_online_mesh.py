#!/usr/bin/env python
"""
Online discrete-grid importance-sampling distillation for mesh luminaires.

The model is conditioned on a normalized 3D/4D viewpoint descriptor and predicts
a conditional logits map over a UV proposal domain. Supervision is teacher
radiance mapped into UV-space mass via the UV-to-solid-angle Jacobian and
optimized as a normalized UV proposal with KL divergence.
"""

import os
import sys
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Ensure repository root is on sys.path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import mitsuba as mi

if "cuda_ad_rgb" in mi.variants():
    mi.set_variant("cuda_ad_rgb")
else:
    mi.set_variant("llvm_ad_rgb")

from configs.config_namespace import load_models_from_config, load_yaml, parse_yaml_args
from utils.importance_sampling_online_mesh_common import (
    _as_tensor,
    _build_scheduler,
    _choose_grid_shape,
    _eval_distilled_radiance,
    _init_ema_state,
    _intersect_scene,
    _load_distilled_teacher,
    _luminance,
    _make_image_grid,
    _make_run_dir,
    _manual_lr_multiplier,
    _optimizer_lr,
    _restore_training_log,
    _restore_training_state_from_ckpt,
    _sample_shell_radii,
    _save_config_snapshot,
    _set_optimizer_lr,
    _setup_training_log,
    _update_ema_state,
)
from utils.importance_sampling_sphcap import (
    build_condition,
    cap_uv_jacobian,
    cap_uv_to_dir,
    normalize,
    perspective_uv_jacobian,
    perspective_uv_to_dir,
    resolve_cap_parameterization,
    resolve_proposal_domain,
    theta_c_from_point,
)
from utils.transforms_torch import sample_uniform_sphere
from utils.utils import (
    bounding_sphere_from_vertices,
    save_exr,
    create_optimizer
)
from vis_scripts.mitsuba_scripts.render_utils import fibonacci_sphere

LOG_MAP_MAX = 80.0

def _sample_view_points(
    batch_size,
    *,
    center,
    radius,
    max_distance,
    device,
    radius_sampling_mode,
    overfit_view_dir=None,
    overfit_distance_multiplier=None,
):
    dtype = center.dtype
    if overfit_view_dir is not None and overfit_distance_multiplier is not None:
        view_dir = normalize(_as_tensor(overfit_view_dir, device=device, dtype=dtype))
        view_distance = float(overfit_distance_multiplier) * (2.0 * float(radius))
        if view_distance > float(max_distance):
            raise ValueError(
                f"Overfit view distance {view_distance:.6g} exceeds max_distance {float(max_distance):.6g}."
            )
        p = center + view_dir * view_distance
        return p[None, :].expand(int(batch_size), 3)

    dir_from_center = sample_uniform_sphere(batch_size, device=device, dtype=dtype)
    r_min = torch.as_tensor(radius, device=device, dtype=dtype)
    r_max = torch.as_tensor(max_distance, device=device, dtype=dtype)
    shell_r = _sample_shell_radii(
        int(batch_size),
        r_min=r_min,
        r_max=r_max,
        device=device,
        dtype=dtype,
        mode=radius_sampling_mode,
    )
    return center + dir_from_center * shell_r[:, None]


def _build_uv_cell_samples(
    resolution: int,
    *,
    samples_per_axis: int,
    stratified: bool,
    jitter: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    resolution = int(resolution)
    samples_per_axis = max(int(samples_per_axis), 1)
    samples_per_cell = samples_per_axis * samples_per_axis

    cell_v, cell_u = torch.meshgrid(
        torch.arange(resolution, device=device, dtype=dtype),
        torch.arange(resolution, device=device, dtype=dtype),
        indexing="ij",
    )
    cell_u = cell_u.reshape(-1, 1)
    cell_v = cell_v.reshape(-1, 1)
    n_cells = int(cell_u.shape[0])

    if stratified:
        sub_v, sub_u = torch.meshgrid(
            torch.arange(samples_per_axis, device=device, dtype=dtype),
            torch.arange(samples_per_axis, device=device, dtype=dtype),
            indexing="ij",
        )
        sub_u = sub_u.reshape(1, samples_per_cell)
        sub_v = sub_v.reshape(1, samples_per_cell)
        frac_u = torch.rand((n_cells, samples_per_cell), device=device, dtype=dtype) if jitter else torch.full(
            (n_cells, samples_per_cell),
            0.5,
            device=device,
            dtype=dtype,
        )
        frac_v = torch.rand((n_cells, samples_per_cell), device=device, dtype=dtype) if jitter else torch.full(
            (n_cells, samples_per_cell),
            0.5,
            device=device,
            dtype=dtype,
        )
        offset_u = (sub_u + frac_u) / float(samples_per_axis)
        offset_v = (sub_v + frac_v) / float(samples_per_axis)
    else:
        if jitter:
            offset_u = torch.rand((n_cells, samples_per_cell), device=device, dtype=dtype)
            offset_v = torch.rand((n_cells, samples_per_cell), device=device, dtype=dtype)
        else:
            offset_u = torch.full((n_cells, samples_per_cell), 0.5, device=device, dtype=dtype)
            offset_v = torch.full((n_cells, samples_per_cell), 0.5, device=device, dtype=dtype)

    u = (cell_u + offset_u) / float(resolution)
    v = (cell_v + offset_v) / float(resolution)
    return torch.stack([u, v], dim=-1).reshape(n_cells * samples_per_cell, 2), samples_per_cell


def _map_uv_to_dir_and_jacobian(
    uv01: torch.Tensor,
    axis: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    proposal_domain: str,
    cap_parameterization: str,
    radius: float,
    perspective_scale: float,
):
    if proposal_domain == "perspective":
        dirs = perspective_uv_to_dir(
            uv01,
            axis,
            theta_c,
            radius=float(radius),
            perspective_scale=float(perspective_scale),
        )
        jac = perspective_uv_jacobian(
            uv01,
            theta_c,
            radius=float(radius),
            perspective_scale=float(perspective_scale),
        )
        return dirs, jac

    dirs = cap_uv_to_dir(
        uv01,
        axis,
        theta_c,
        parameterization=cap_parameterization,
    )
    jac = cap_uv_jacobian(
        uv01,
        theta_c,
        parameterization=cap_parameterization,
    )
    return dirs, jac


def _eval_teacher_rgb_on_grid(
    *,
    points: torch.Tensor,
    center: torch.Tensor,
    radius: float,
    uv_grid: torch.Tensor,
    proposal_domain: str,
    cap_parameterization: str,
    perspective_scale: float,
    scene,
    distill_ctx: dict,
    distill_tile_size: int,
    ray_tile_size: int,
):
    b = int(points.shape[0])
    p = int(uv_grid.shape[0])
    device = points.device
    dtype = points.dtype

    theta_c = theta_c_from_point(points, center, radius)
    axis = center - points

    uv_rep = uv_grid[None, :, :].expand(b, -1, -1).reshape(b * p, 2)
    axis_rep = axis[:, None, :].expand(-1, p, -1).reshape(b * p, 3)
    theta_rep = theta_c[:, None].expand(-1, p).reshape(b * p)
    point_rep = points[:, None, :].expand(-1, p, -1).reshape(b * p, 3)

    dirs_rep, jac_rep = _map_uv_to_dir_and_jacobian(
        uv_rep,
        axis_rep,
        theta_rep,
        proposal_domain=proposal_domain,
        cap_parameterization=cap_parameterization,
        radius=float(radius),
        perspective_scale=float(perspective_scale),
    )

    total = int(dirs_rep.shape[0])
    ray_chunk = int(ray_tile_size) if int(ray_tile_size) > 0 else total
    teacher_rgb = torch.zeros((total, 3), device=device, dtype=dtype)

    for start in range(0, total, ray_chunk):
        end = min(total, start + ray_chunk)
        origins_tile = point_rep[start:end]
        dirs_tile = dirs_rep[start:end]
        hit_mask, hit_pos_full, hit_nrm_full = _intersect_scene(
            scene,
            origins_tile,
            dirs_tile,
            allow_empty=True,
        )
        if not torch.any(hit_mask):
            continue
        teacher_rgb_tile = _eval_distilled_radiance(
            distill_ctx["model"],
            hit_pos_full[hit_mask],
            dirs_tile[hit_mask],
            hit_nrm_full[hit_mask],
            bbox_min_t=distill_ctx["bbox_min_t"],
            bbox_span_t=distill_ctx["bbox_span_t"],
            shell_center_t=distill_ctx["center_t"],
            coords_dir=distill_ctx["coords_dir"],
            dir_space=distill_ctx["dir_space"],
            tcnn_input_mode=distill_ctx["tcnn_input_mode"],
            tile_size=distill_tile_size,
        )
        teacher_rgb[start:end][hit_mask] = torch.nan_to_num(
            teacher_rgb_tile,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(min=0.0)

    teacher_rgb = teacher_rgb.reshape(b, p, 3)
    jac = jac_rep.reshape(b, p)
    return teacher_rgb, jac


def _predict_log_map(model: torch.nn.Module, condition: torch.Tensor) -> torch.Tensor:
    # tcnn backends are strict about dtype/layout; keep this path explicit.
    condition = condition.to(dtype=torch.float32).contiguous()
    if hasattr(model, "predict_log_map"):
        out = model.predict_log_map(condition)
    else:
        try:
            out = model(c=condition)
        except TypeError:
            out = model(condition=condition)
    if out.ndim == 3:
        out = out.unsqueeze(1)
    if out.ndim != 4:
        raise RuntimeError(f"Model output must have shape (N,C,H,W), got {tuple(out.shape)}.")
    return out


def _proposal_log_mass_from_logits_map(logits_map: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    logits_map = torch.nan_to_num(logits_map, nan=0.0, posinf=0.0, neginf=0.0)
    if logits_map.ndim != 4:
        raise RuntimeError(f"Expected logits map with 4 dims, got {tuple(logits_map.shape)}.")
    n, c, h, w = logits_map.shape
    if c != 1:
        raise RuntimeError(
            "Discrete KL trainer expects map_channels=1 so proposal logits can be normalized with softmax."
        )
    flat_logits = logits_map[:, 0].reshape(n, -1)
    log_mass = F.log_softmax(flat_logits, dim=1)
    return log_mass.reshape(n, h, w), h, w


def _proposal_mass_from_logits_map(logits_map: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    log_mass, h, w = _proposal_log_mass_from_logits_map(logits_map)
    return log_mass.exp(), h, w


def _normalized_mass_from_linear_map(linear_map: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    linear_map = torch.nan_to_num(linear_map, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    if linear_map.ndim != 4:
        raise RuntimeError(f"Expected linear map with 4 dims, got {tuple(linear_map.shape)}.")
    n, c, h, w = linear_map.shape
    if c == 1:
        scalar = linear_map[:, 0]
    elif c == 3:
        scalar = _luminance(linear_map.permute(0, 2, 3, 1)).reshape(n, h, w)
    else:
        raise RuntimeError(f"Discrete map channels must be 1 or 3, got {c}.")
    flat = scalar.reshape(n, -1)
    sums = flat.sum(dim=1, keepdim=True)
    uniform = torch.full_like(flat, 1.0 / float(max(flat.shape[1], 1)))
    mass = torch.where(sums > 0.0, flat / sums.clamp(min=1e-12), uniform)
    return mass.reshape(n, h, w), h, w


def _lookup_mass_uv(uv01: torch.Tensor, mass_map: torch.Tensor) -> torch.Tensor:
    h = int(mass_map.shape[0])
    w = int(mass_map.shape[1])
    u = torch.clamp(uv01[:, 0], 0.0, 1.0 - 1e-6)
    v = torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-6)
    px = (u * float(w)).long().clamp(0, w - 1)
    py = (v * float(h)).long().clamp(0, h - 1)
    return mass_map[py, px]


def _lookup_rgb_uv(uv01: torch.Tensor, rgb_map: torch.Tensor) -> torch.Tensor:
    if rgb_map.ndim != 3 or int(rgb_map.shape[0]) != 3:
        raise ValueError(f"Expected rgb_map shape (3,H,W), got {tuple(rgb_map.shape)}.")
    h = int(rgb_map.shape[1])
    w = int(rgb_map.shape[2])
    u = torch.clamp(uv01[:, 0], 0.0, 1.0 - 1e-6)
    v = torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-6)
    px = (u * float(w)).long().clamp(0, w - 1)
    py = (v * float(h)).long().clamp(0, h - 1)
    return rgb_map[:, py, px].permute(1, 0).contiguous()


def _upsample_2d_nearest(field_2d: torch.Tensor, out_res: int) -> torch.Tensor:
    if field_2d.ndim != 2:
        raise ValueError(f"Expected 2D tensor for upsampling, got {tuple(field_2d.shape)}.")
    if int(out_res) <= 0:
        raise ValueError(f"out_res must be > 0, got {out_res}.")
    return F.interpolate(
        field_2d.unsqueeze(0).unsqueeze(0),
        size=(int(out_res), int(out_res)),
        mode="nearest",
    )[0, 0]


def _upsample_hwc_nearest(image_hwc: torch.Tensor, out_res: int) -> torch.Tensor:
    if image_hwc.ndim != 3:
        raise ValueError(f"Expected HWC tensor for upsampling, got {tuple(image_hwc.shape)}.")
    if int(out_res) <= 0:
        raise ValueError(f"out_res must be > 0, got {out_res}.")
    chw = image_hwc.permute(2, 0, 1).unsqueeze(0)
    up = F.interpolate(chw, size=(int(out_res), int(out_res)), mode="nearest")[0]
    return up.permute(1, 2, 0).contiguous()


def _teacher_uv_target_from_rgb(
    teacher_rgb: torch.Tensor,
    jac: torch.Tensor,
    *,
    batch_size: int,
    grid_resolution: int,
    samples_per_cell: int,
    map_channels: int,
    target_space: str = "jacobian_weighted_rgb_uv_grid",
) -> torch.Tensor:
    cells = int(grid_resolution) * int(grid_resolution)
    teacher_rgb_cells = teacher_rgb.reshape(batch_size, cells, int(samples_per_cell), 3).clamp(min=0.0)
    jac_cells = jac.reshape(batch_size, cells, int(samples_per_cell), 1).clamp(min=0.0)
    target_key = str(target_space).strip().lower()
    if target_key == "jacobian_weighted_rgb_uv_grid":
        teacher_uv_rgb = (teacher_rgb_cells * jac_cells).mean(dim=2)
    elif target_key == "pure_radiance_uv_grid":
        teacher_uv_rgb = teacher_rgb_cells.mean(dim=2)
    else:
        raise ValueError(
            f"Unsupported target_space '{target_space}'. "
            "Expected one of {'jacobian_weighted_rgb_uv_grid', 'pure_radiance_uv_grid'}."
        )
    teacher_uv_rgb = teacher_uv_rgb.reshape(batch_size, grid_resolution, grid_resolution, 3)
    if int(map_channels) == 1:
        return _luminance(teacher_uv_rgb).reshape(batch_size, 1, grid_resolution, grid_resolution)
    if int(map_channels) == 3:
        return teacher_uv_rgb.permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"map_channels must be 1 or 3, got {map_channels}.")


def _sample_training_batch(
    *,
    batch_size,
    center,
    radius,
    max_distance,
    include_theta_c,
    radius_sampling_mode,
    proposal_domain,
    cap_parameterization,
    perspective_scale,
    map_channels,
    grid_resolution,
    device,
    scene,
    distill_ctx,
    distill_tile_size,
    ray_tile_size,
    train_cell_jitter_samples_per_axis,
    train_cell_jitter_stratified,
    overfit_view_dir=None,
    overfit_distance_multiplier=None,
):
    points = _sample_view_points(
        batch_size,
        center=center,
        radius=radius,
        max_distance=max_distance,
        device=device,
        radius_sampling_mode=radius_sampling_mode,
        overfit_view_dir=overfit_view_dir,
        overfit_distance_multiplier=overfit_distance_multiplier,
    )
    theta_c = theta_c_from_point(points, center, radius)
    condition = build_condition(
        points,
        center,
        max_distance=max_distance,
        include_theta_c=include_theta_c,
        theta_c=theta_c,
        enforce_max_distance=True,
    )
    uv_grid, samples_per_cell = _build_uv_cell_samples(
        grid_resolution,
        samples_per_axis=int(train_cell_jitter_samples_per_axis),
        stratified=bool(train_cell_jitter_stratified),
        jitter=True,
        device=device,
        dtype=points.dtype,
    )
    teacher_rgb, jac = _eval_teacher_rgb_on_grid(
        points=points,
        center=center,
        radius=radius,
        uv_grid=uv_grid,
        proposal_domain=proposal_domain,
        cap_parameterization=cap_parameterization,
        perspective_scale=perspective_scale,
        scene=scene,
        distill_ctx=distill_ctx,
        distill_tile_size=distill_tile_size,
        ray_tile_size=ray_tile_size,
    )
    b = int(points.shape[0])
    r = int(grid_resolution)
    target_linear = _teacher_uv_target_from_rgb(
        teacher_rgb,
        jac,
        batch_size=b,
        grid_resolution=r,
        samples_per_cell=samples_per_cell,
        map_channels=map_channels,
    )
    target_linear = target_linear.clamp(min=0.0)
    target_mass, _, _ = _normalized_mass_from_linear_map(target_linear)
    return condition, target_mass


@torch.no_grad()
def _render_validation(
    *,
    model,
    center,
    radius,
    max_distance,
    include_theta_c,
    view_distances,
    num_views,
    hist_res,
    grid_resolution,
    chunk_size,
    model_output_dir,
    gt_output_dir,
    device,
    compute_gt,
    scene,
    distill_ctx,
    distill_tile_size,
    ray_tile_size,
    proposal_domain,
    cap_parameterization,
    perspective_scale,
    map_channels,
    validation_gt_box_filter_samples_per_axis,
):
    model_output_dir = Path(model_output_dir)
    model_output_dir.mkdir(parents=True, exist_ok=True)
    gt_output_dir = Path(gt_output_dir)
    gt_output_dir.mkdir(parents=True, exist_ok=True)
    diameter = radius * 2.0
    u = (torch.arange(hist_res, device=device, dtype=center.dtype) + 0.5) / hist_res
    v = (torch.arange(hist_res, device=device, dtype=center.dtype) + 0.5) / hist_res
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uv01 = torch.stack([uu, vv], dim=-1).reshape(-1, 2)
    gt_grid_res = int(grid_resolution)
    if gt_grid_res <= 0:
        raise ValueError(f"grid_resolution must be > 0 for validation GT, got {gt_grid_res}.")
    uv01_grid_box, gt_samples_per_cell = _build_uv_cell_samples(
        gt_grid_res,
        samples_per_axis=int(validation_gt_box_filter_samples_per_axis),
        stratified=True,
        jitter=False,
        device=device,
        dtype=center.dtype,
    )

    view_dirs = np.array(fibonacci_sphere(int(num_views)), dtype=np.float32)
    save_rgb_uv = int(map_channels) == 3
    for dist_mult in view_distances:
        view_distance = dist_mult * diameter
        if view_distance > max_distance:
            raise ValueError(
                f"Validation view distance {view_distance:.4f} exceeds max_distance {max_distance:.4f}"
            )
        dist_tag = f"{float(dist_mult):.2f}".replace(".", "p")
        model_hist_images = []
        model_uv_images = []
        model_rgb_uv_images = []
        gt_hist_images = []
        gt_uv_images = []
        gt_rgb_uv_images = []
        gt_hist_gridres_images = []
        gt_uv_gridres_images = []
        gt_rgb_uv_gridres_images = []

        for view_idx, view_dir in enumerate(view_dirs):
            view_pos = center + _as_tensor(view_dir, device=device) * view_distance
            theta_c = theta_c_from_point(view_pos[None, :], center, radius)
            condition = build_condition(
                view_pos[None, :],
                center,
                max_distance=max_distance,
                include_theta_c=include_theta_c,
                theta_c=theta_c,
                enforce_max_distance=True,
            )

            axis = (center - view_pos)[None, :].expand(uv01.shape[0], 3)
            theta_rep = theta_c.expand(uv01.shape[0])
            dir_world, jac = _map_uv_to_dir_and_jacobian(
                uv01,
                axis,
                theta_rep,
                proposal_domain=proposal_domain,
                cap_parameterization=cap_parameterization,
                radius=float(radius),
                perspective_scale=float(perspective_scale),
            )
            jac_img = jac.view(hist_res, hist_res)

            pred_logits = _predict_log_map(model, condition).float()
            mass_map, map_h, map_w = _proposal_mass_from_logits_map(pred_logits)
            mass_lookup = _lookup_mass_uv(uv01, mass_map[0])
            q_uv_density = mass_lookup * float(map_h * map_w)
            model_uv = q_uv_density.view(hist_res, hist_res)
            model_uv = model_uv / model_uv.sum().clamp(min=1e-12)
            model_hist = (q_uv_density / jac.clamp(min=1e-12)).view(hist_res, hist_res)
            solid_norm = (model_hist * jac_img).sum().clamp(min=1e-12)
            model_hist = model_hist / solid_norm

            model_hist_img = model_hist.detach().cpu().numpy()
            model_hist_img = np.repeat(model_hist_img[..., None], 3, axis=2)
            model_hist_images.append(model_hist_img)
            model_uv_img = model_uv.detach().cpu().numpy()
            model_uv_img = np.repeat(model_uv_img[..., None], 3, axis=2)
            model_uv_images.append(model_uv_img)
            if save_rgb_uv:
                pred_linear = pred_logits
                pred_linear = torch.nan_to_num(pred_linear, nan=0.0, posinf=0.0, neginf=0.0)
                pred_rgb = _lookup_rgb_uv(uv01, pred_linear[0]).view(hist_res, hist_res, 3)
                model_rgb_uv_images.append(pred_rgb.detach().cpu().numpy())

            teacher_lum = torch.zeros(uv01.shape[0], device=device, dtype=center.dtype)
            teacher_rgb_full = None
            if compute_gt and save_rgb_uv:
                teacher_rgb_full = torch.zeros((uv01.shape[0], 3), device=device, dtype=center.dtype)
            if compute_gt:
                total = uv01.shape[0]
                for start in range(0, total, chunk_size):
                    end = min(total, start + chunk_size)
                    origins_tile = view_pos[None, :].expand(end - start, 3)
                    dirs_tile = dir_world[start:end]
                    hit_mask_t, hit_pos_t_full, hit_nrm_t_full = _intersect_scene(
                        scene,
                        origins_tile,
                        dirs_tile,
                        allow_empty=True,
                    )
                    if not torch.any(hit_mask_t):
                        continue
                    teacher_rgb = _eval_distilled_radiance(
                        distill_ctx["model"],
                        hit_pos_t_full[hit_mask_t],
                        dirs_tile[hit_mask_t],
                        hit_nrm_t_full[hit_mask_t],
                        bbox_min_t=distill_ctx["bbox_min_t"],
                        bbox_span_t=distill_ctx["bbox_span_t"],
                        shell_center_t=distill_ctx["center_t"],
                        coords_dir=distill_ctx["coords_dir"],
                        dir_space=distill_ctx["dir_space"],
                        tcnn_input_mode=distill_ctx["tcnn_input_mode"],
                        tile_size=distill_tile_size,
                    )
                    teacher_rgb = torch.nan_to_num(teacher_rgb, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
                    tile_idx = torch.arange(start, end, device=device)
                    tile_hit_idx = tile_idx[hit_mask_t]
                    teacher_lum[tile_hit_idx] = _luminance(teacher_rgb).clamp(min=0.0)
                    if teacher_rgb_full is not None:
                        teacher_rgb_full[tile_hit_idx] = teacher_rgb
                gt_hist = teacher_lum.view(hist_res, hist_res)
                gt_norm = (gt_hist * jac_img).sum().clamp(min=1e-12)
                gt_hist = gt_hist / gt_norm
                gt_hist_img = gt_hist.detach().cpu().numpy()
                gt_hist_img = np.repeat(gt_hist_img[..., None], 3, axis=2)
                gt_hist_images.append(gt_hist_img)
                gt_uv = (teacher_lum * jac).view(hist_res, hist_res)
                gt_uv = gt_uv / gt_uv.sum().clamp(min=1e-12)
                gt_uv_img = gt_uv.detach().cpu().numpy()
                gt_uv_img = np.repeat(gt_uv_img[..., None], 3, axis=2)
                gt_uv_images.append(gt_uv_img)
                if teacher_rgb_full is not None:
                    gt_rgb_uv = (teacher_rgb_full * jac[:, None]).view(hist_res, hist_res, 3)
                    gt_rgb_uv_images.append(gt_rgb_uv.detach().cpu().numpy())

                teacher_rgb_grid, jac_grid = _eval_teacher_rgb_on_grid(
                    points=view_pos[None, :],
                    center=center,
                    radius=radius,
                    uv_grid=uv01_grid_box,
                    proposal_domain=proposal_domain,
                    cap_parameterization=cap_parameterization,
                    perspective_scale=perspective_scale,
                    scene=scene,
                    distill_ctx=distill_ctx,
                    distill_tile_size=distill_tile_size,
                    ray_tile_size=ray_tile_size,
                )
                teacher_uv_grid = _teacher_uv_target_from_rgb(
                    teacher_rgb_grid,
                    jac_grid,
                    batch_size=1,
                    grid_resolution=gt_grid_res,
                    samples_per_cell=gt_samples_per_cell,
                    map_channels=3,
                )[0].permute(1, 2, 0).contiguous()
                teacher_uv_lum_grid = _luminance(teacher_uv_grid).clamp(min=0.0)

                gt_uv_grid_vis = _upsample_2d_nearest(teacher_uv_lum_grid, hist_res)
                gt_uv_grid_vis = gt_uv_grid_vis / gt_uv_grid_vis.sum().clamp(min=1e-12)
                gt_hist_grid_vis = gt_uv_grid_vis / jac_img.clamp(min=1e-12)
                gt_grid_norm = (gt_hist_grid_vis * jac_img).sum().clamp(min=1e-12)
                gt_hist_grid_vis = gt_hist_grid_vis / gt_grid_norm
                gt_hist_grid_img = gt_hist_grid_vis.detach().cpu().numpy()
                gt_hist_grid_img = np.repeat(gt_hist_grid_img[..., None], 3, axis=2)
                gt_hist_gridres_images.append(gt_hist_grid_img)

                gt_uv_grid_img = gt_uv_grid_vis.detach().cpu().numpy()
                gt_uv_grid_img = np.repeat(gt_uv_grid_img[..., None], 3, axis=2)
                gt_uv_gridres_images.append(gt_uv_grid_img)

                if save_rgb_uv:
                    gt_rgb_uv_grid_vis = _upsample_hwc_nearest(teacher_uv_grid, hist_res)
                    gt_rgb_uv_gridres_images.append(gt_rgb_uv_grid_vis.detach().cpu().numpy())

        rows, cols = _choose_grid_shape(len(model_hist_images))
        model_hist_grid = _make_image_grid(model_hist_images, rows, cols)
        model_hist_grid_path = model_output_dir / f"val_model_grid_d{dist_tag}.exr"
        save_exr(str(model_hist_grid_path), model_hist_grid)
        model_uv_grid = _make_image_grid(model_uv_images, rows, cols)
        model_uv_grid_path = model_output_dir / f"val_model_uv_grid_d{dist_tag}.exr"
        save_exr(str(model_uv_grid_path), model_uv_grid)
        if save_rgb_uv and model_rgb_uv_images:
            model_rgb_uv_grid = _make_image_grid(model_rgb_uv_images, rows, cols)
            model_rgb_uv_grid_path = model_output_dir / f"val_model_rgb_uv_grid_d{dist_tag}.exr"
            save_exr(str(model_rgb_uv_grid_path), model_rgb_uv_grid)
        if compute_gt and gt_hist_images:
            gt_hist_grid = _make_image_grid(gt_hist_images, rows, cols)
            gt_hist_grid_path = gt_output_dir / f"val_gt_grid_d{dist_tag}.exr"
            save_exr(str(gt_hist_grid_path), gt_hist_grid)
            gt_uv_grid = _make_image_grid(gt_uv_images, rows, cols)
            gt_uv_grid_path = gt_output_dir / f"val_gt_uv_grid_d{dist_tag}.exr"
            save_exr(str(gt_uv_grid_path), gt_uv_grid)
            if save_rgb_uv and gt_rgb_uv_images:
                gt_rgb_uv_grid = _make_image_grid(gt_rgb_uv_images, rows, cols)
                gt_rgb_uv_grid_path = gt_output_dir / f"val_gt_rgb_uv_grid_d{dist_tag}.exr"
                save_exr(str(gt_rgb_uv_grid_path), gt_rgb_uv_grid)
            if gt_hist_gridres_images:
                gt_hist_gridres = _make_image_grid(gt_hist_gridres_images, rows, cols)
                gt_hist_gridres_path = gt_output_dir / f"val_gt_grid_r{gt_grid_res}_d{dist_tag}.exr"
                save_exr(str(gt_hist_gridres_path), gt_hist_gridres)
            if gt_uv_gridres_images:
                gt_uv_gridres = _make_image_grid(gt_uv_gridres_images, rows, cols)
                gt_uv_gridres_path = gt_output_dir / f"val_gt_uv_grid_r{gt_grid_res}_d{dist_tag}.exr"
                save_exr(str(gt_uv_gridres_path), gt_uv_gridres)
            if save_rgb_uv and gt_rgb_uv_gridres_images:
                gt_rgb_uv_gridres = _make_image_grid(gt_rgb_uv_gridres_images, rows, cols)
                gt_rgb_uv_gridres_path = gt_output_dir / f"val_gt_rgb_uv_grid_r{gt_grid_res}_d{dist_tag}.exr"
                save_exr(str(gt_rgb_uv_gridres_path), gt_rgb_uv_gridres)


def parse_args():
    args = parse_yaml_args()
    if not getattr(args, "cfg_path", None):
        raise ValueError("Missing --config for YAML config.")

    cfg = load_yaml(args.cfg_path)
    if "model" not in cfg and "models" not in cfg:
        raise ValueError("Config must include a 'model' section.")

    required = [
        "samples_dim",
        "condition_dim",
        "batch_size",
        "steps_per_epoch",
        "n_epochs",
        "lr",
        "distill_ckpt",
        "distill_tcnn_config",
        "xml_file",
        "grid_resolution",
        "map_channels",
    ]
    missing = [key for key in required if not hasattr(args, key)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if int(args.samples_dim) != 2:
        raise ValueError("This discrete trainer expects samples_dim=2.")

    include_theta_c = bool(getattr(args, "include_theta_c", False))
    expected_cond_dim = 3 + (1 if include_theta_c else 0)
    if int(args.condition_dim) != expected_cond_dim:
        raise ValueError(
            f"condition_dim must be {expected_cond_dim} when include_theta_c={include_theta_c}."
        )
    map_channels = int(getattr(args, "map_channels", 1))
    if map_channels != 1:
        raise ValueError(
            f"This discrete KL trainer expects map_channels=1, got {map_channels}."
        )
    grid_resolution = int(getattr(args, "grid_resolution", 0))
    if grid_resolution <= 0:
        raise ValueError(f"grid_resolution must be > 0, got {grid_resolution}.")
    train_cell_jitter_samples_per_axis = int(getattr(args, "train_cell_jitter_samples_per_axis", 1) or 1)
    if train_cell_jitter_samples_per_axis <= 0:
        raise ValueError(
            "train_cell_jitter_samples_per_axis must be > 0, "
            f"got {train_cell_jitter_samples_per_axis}."
        )
    validation_gt_box_filter_samples_per_axis = int(
        getattr(args, "validation_gt_box_filter_samples_per_axis", 0) or 0
    )
    if validation_gt_box_filter_samples_per_axis < 0:
        raise ValueError(
            "validation_gt_box_filter_samples_per_axis must be >= 0, "
            f"got {validation_gt_box_filter_samples_per_axis}."
        )

    args.cap_parameterization = resolve_cap_parameterization(
        getattr(args, "cap_parameterization", None),
        default="theta",
    )
    args.proposal_domain = resolve_proposal_domain(
        getattr(args, "proposal_domain", None),
        default="sphcap",
    )

    return args


def main():
    args = parse_args()
    device = torch.device(
        getattr(args, "device", "cuda" if torch.cuda.is_available() else "cpu")
    )

    models_dict = load_models_from_config(args.cfg_path)
    if len(models_dict) != 1:
        raise ValueError("This trainer supports a single model only.")
    model, model_cfg = list(models_dict.values())[0]
    model = model.to(device)
    model_backend = str(
        getattr(
            model,
            "network_backend",
            model_cfg.get("network_backend", "tcnn"),
        )
    ).strip().lower()
    if model_backend not in {"tcnn", "torch"}:
        raise ValueError(
            f"Unsupported discrete-grid model backend '{model_backend}'. "
            "Expected one of {'tcnn','torch'}."
        )
    if model_backend == "tcnn" and device.type != "cuda":
        raise RuntimeError(
            "Discrete-grid model is configured with network_backend='tcnn', "
            f"but selected device is '{device}'. Please use CUDA."
        )
    tcnn_cfg = model_cfg.get("tcnn_config", None)
    if tcnn_cfg is None:
        tcnn_cfg = model_cfg.get("tcnn_config_path", None)

    distill_ckpt = getattr(args, "distill_ckpt", None)
    distill_tcnn_config = getattr(args, "distill_tcnn_config", None)
    distill_coords_dir = getattr(args, "distill_coords_dir", None)
    distill_dir_space = getattr(args, "distill_dir_space", None)
    distill_tile_size = int(getattr(args, "distill_tile_size", 0) or 0)
    ray_tile_size = int(getattr(args, "ray_tile_size", 0) or 0)
    if distill_ckpt is None or distill_tcnn_config is None:
        raise ValueError("distill_ckpt and distill_tcnn_config are required.")

    xml_file = getattr(args, "xml_file", None)
    if not xml_file:
        raise ValueError("xml_file is required for mesh intersection.")

    distill_net, distill_coords_dir, distill_dir_space, distill_tcnn_input_mode = _load_distilled_teacher(
        distill_ckpt,
        distill_tcnn_config,
        device,
        coords_dir=distill_coords_dir,
        dir_space=distill_dir_space,
    )

    print(f"Loading scene: {xml_file}")
    scene = mi.load_file(xml_file)

    max_dist_mult = float(getattr(args, "max_distance_multiplier", 10.0))

    assert xml_file is not None, "xml_file must be specified to compute bounding sphere."
    sphere_center, sphere_radius = bounding_sphere_from_vertices(xml_file)

    diameter = sphere_radius * 2.0
    max_distance = max_dist_mult * diameter

    center = _as_tensor(sphere_center, device=device)
    include_theta_c = bool(getattr(args, "include_theta_c", False))

    radius_t = torch.as_tensor(sphere_radius, device=device, dtype=center.dtype)
    bbox_min_t = center - radius_t
    bbox_max_t = center + radius_t
    bbox_span_t = bbox_max_t - bbox_min_t
    bbox_span_t = torch.where(bbox_span_t == 0, torch.ones_like(bbox_span_t), bbox_span_t)

    distill_ctx = {
        "model": distill_net,
        "coords_dir": distill_coords_dir,
        "dir_space": distill_dir_space,
        "tcnn_input_mode": distill_tcnn_input_mode,
        "bbox_min_t": bbox_min_t,
        "bbox_span_t": bbox_span_t,
        "center_t": center,
    }

    if distill_tile_size <= 0:
        distill_tile_size = int(getattr(args, "validation_chunk", 262144))
    if ray_tile_size <= 0:
        ray_tile_size = distill_tile_size

    proposal_domain = str(getattr(args, "proposal_domain", "sphcap"))
    cap_parameterization = str(getattr(args, "cap_parameterization", "theta"))
    perspective_scale = float(getattr(args, "perspective_scale", 1.0) or 1.0)
    grid_resolution = int(getattr(args, "grid_resolution", 16))
    map_channels = int(getattr(args, "map_channels", 1))

    experiments_dir = getattr(args, "experiments_dir", "experiments")
    run_dir = _make_run_dir(experiments_dir, "is_discrete_online_mesh")
    ckpt_dir = run_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    val_dir = run_dir / "validation"
    gt_dir = val_dir / "gt"
    writer = None
    log_file = None
    stdout_orig = None
    stderr_orig = None
    try:
        cfg_snapshot_path = _save_config_snapshot(args, run_dir)
        log_path, log_file, stdout_orig, stderr_orig = _setup_training_log(run_dir)
        print(f"Training log: {log_path}")
        print(f"Config snapshot: {cfg_snapshot_path}")

        writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))

        optimizer, lr = create_optimizer(model, args)
        base_lr = _optimizer_lr(optimizer)
        grad_clip = float(getattr(args, "grad_clip_norm", 0.0))
        loss_scale = float(getattr(args, "loss_scale", 1.0))
        skip_nonfinite_steps = bool(getattr(args, "skip_nonfinite_steps", True))
        nonfinite_log_limit = int(getattr(args, "nonfinite_log_limit", 20))

        log_freq = int(getattr(args, "log_freq", 50))
        save_freq = int(getattr(args, "save_freq", 1))
        steps_per_epoch = int(args.steps_per_epoch)
        n_epochs = int(args.n_epochs)
        batch_size = int(args.batch_size)

        validation_enabled = bool(getattr(args, "validation_enabled", True))
        validation_every = int(getattr(args, "validation_every", 1))
        validation_views = int(getattr(args, "validation_views", 6))
        validation_distances = getattr(args, "validation_distance_multipliers", [1, 5, 10])
        hist_res = int(getattr(args, "validation_hist_res", 256))
        val_chunk = int(getattr(args, "validation_chunk", 262144))
        train_cell_jitter_samples_per_axis = int(getattr(args, "train_cell_jitter_samples_per_axis", 1) or 1)
        train_cell_jitter_stratified = bool(getattr(args, "train_cell_jitter_stratified", True))
        validation_gt_box_filter_samples_per_axis_cfg = int(
            getattr(args, "validation_gt_box_filter_samples_per_axis", 0) or 0
        )
        validation_gt_box_filter_samples_per_axis = (
            validation_gt_box_filter_samples_per_axis_cfg
            if validation_gt_box_filter_samples_per_axis_cfg > 0
            else max(int(math.ceil(float(hist_res) / float(grid_resolution))), 1)
        )
        ema_decay = float(getattr(args, "ema_decay", 0.0))
        radius_sampling_mode = str(getattr(args, "radius_sampling_mode", "log_uniform")).lower()
        if radius_sampling_mode not in {"volume", "uniform", "log_uniform"}:
            raise ValueError(
                f"Unsupported radius_sampling_mode '{radius_sampling_mode}'. "
                "Expected one of {'volume', 'uniform', 'log_uniform'}."
            )

        scheduler_cfg = _build_scheduler(
            optimizer,
            args,
            base_lr=base_lr,
            n_epochs=n_epochs,
            steps_per_epoch=steps_per_epoch,
        )
        ema_state = _init_ema_state(model, ema_decay)
        resume_from_ckpt = getattr(args, "resume_from_ckpt", None)
        load_only_model_weights = bool(getattr(args, "load_only_model_weights", False))
        start_epoch = 1
        resumed_epoch = 0
        global_step = 0
        skipped_nonfinite_total = 0
        if resume_from_ckpt:
            (
                start_epoch,
                resumed_epoch,
                global_step,
                skipped_nonfinite_total,
                ema_state,
            ) = _restore_training_state_from_ckpt(
                str(resume_from_ckpt),
                model=model,
                optimizer=optimizer,
                scheduler_cfg=scheduler_cfg,
                ema_state=ema_state,
                steps_per_epoch=steps_per_epoch,
                device=device,
                load_only_model_weights=load_only_model_weights,
            )

        print(f"Run dir: {run_dir}")
        print(f"Device: {device}")
        print(f"Sphere radius: {sphere_radius:.4f}, max distance: {max_distance:.4f}")
        print(f"Distilled teacher: {distill_ckpt}")
        print(f"Distilled coords_dir={distill_coords_dir}, dir_space={distill_dir_space}")
        print(f"Distilled tcnn_input_mode={distill_tcnn_input_mode}")
        print(
            "Proposal domain: {domain}, cap_parameterization: {param}, perspective_scale: {scale:.6g}".format(
                domain=proposal_domain,
                param=cap_parameterization,
                scale=perspective_scale,
            )
        )
        print(f"Discrete model backend: {model_backend}")
        if model_backend == "tcnn":
            cfg_kind = "none"
            if isinstance(tcnn_cfg, dict):
                cfg_kind = "dict"
            elif isinstance(tcnn_cfg, str):
                cfg_kind = f"path:{tcnn_cfg}"
        print(f"Discrete model tcnn_config: {cfg_kind}")
        print(f"Grid supervision: resolution={grid_resolution}, map_channels={map_channels}")
        print(
            "Coarse-cell training target (normalized UV mass, KL): "
            f"samples_per_axis={train_cell_jitter_samples_per_axis}, "
            f"stratified={train_cell_jitter_stratified}"
        )
        print(
            "Validation coarse GT box filter: "
            f"samples_per_axis={validation_gt_box_filter_samples_per_axis} "
            f"(cfg={validation_gt_box_filter_samples_per_axis_cfg})"
        )
        print(f"Radius sampling mode: {radius_sampling_mode}")
        print(
            f"LR schedule: mode={scheduler_cfg['mode']}, warmup_steps={scheduler_cfg['warmup_steps']}, "
            f"min_lr_ratio={scheduler_cfg['min_lr_ratio']:.6f}, lr_min={scheduler_cfg['lr_min']:.6g}"
        )
        print(f"EMA decay: {ema_decay:.6f}")
        print(
            "Stability guards: "
            f"skip_nonfinite_steps={skip_nonfinite_steps}"
        )
        if resume_from_ckpt:
            print(
                "Resume: "
                f"ckpt={resume_from_ckpt}, "
                f"load_only_model_weights={load_only_model_weights}, "
                f"start_epoch={start_epoch}, "
                f"resumed_epoch={resumed_epoch}, "
                f"global_step={global_step}"
            )
        # Keep tqdm updates in the interactive terminal only; avoid flooding training.log.
        pbar_stream = stderr_orig if stderr_orig is not None else sys.stderr
        show_pbar = bool(getattr(pbar_stream, "isatty", lambda: False)())

        if start_epoch > n_epochs:
            print(
                f"Nothing to train: start_epoch={start_epoch} is greater than n_epochs={n_epochs}."
            )

        for epoch in range(start_epoch, n_epochs + 1):
            model.train()
            epoch_loss = 0.0
            epoch_steps = 0
            skipped_nonfinite_epoch = 0
            pbar = tqdm(
                range(steps_per_epoch),
                desc=f"Epoch {epoch}/{n_epochs}",
                file=pbar_stream,
                disable=not show_pbar,
            )
            for step in pbar:
                if scheduler_cfg["kind"] == "manual":
                    lr_mult = _manual_lr_multiplier(global_step, scheduler_cfg)
                    _set_optimizer_lr(optimizer, scheduler_cfg["base_lr"] * lr_mult)

                condition, target_mass = _sample_training_batch(
                    batch_size=batch_size,
                    center=center,
                    radius=sphere_radius,
                    max_distance=max_distance,
                    include_theta_c=include_theta_c,
                    radius_sampling_mode=radius_sampling_mode,
                    proposal_domain=proposal_domain,
                    cap_parameterization=cap_parameterization,
                    perspective_scale=perspective_scale,
                    map_channels=map_channels,
                    grid_resolution=grid_resolution,
                    device=device,
                    scene=scene,
                    distill_ctx=distill_ctx,
                    distill_tile_size=distill_tile_size,
                    ray_tile_size=ray_tile_size,
                    train_cell_jitter_samples_per_axis=train_cell_jitter_samples_per_axis,
                    train_cell_jitter_stratified=train_cell_jitter_stratified,
                    overfit_view_dir=getattr(args, "overfit_view_dir", None)
                    if bool(getattr(args, "overfit_enabled", False))
                    else None,
                    overfit_distance_multiplier=getattr(args, "overfit_distance_multiplier", None)
                    if bool(getattr(args, "overfit_enabled", False))
                    else None,
                )
                if skip_nonfinite_steps and (
                    not torch.isfinite(condition).all().item()
                    or not torch.isfinite(target_mass).all().item()
                ):
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite condition/target."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue

                pred_logits = _predict_log_map(model, condition)
                if (
                    int(pred_logits.shape[0]) != int(target_mass.shape[0])
                    or tuple(pred_logits.shape[2:]) != tuple(target_mass.shape[1:])
                ):
                    raise RuntimeError(
                        "Predicted map shape {pred_shape} does not match target mass shape {target_shape}.".format(
                            pred_shape=tuple(pred_logits.shape),
                            target_shape=tuple(target_mass.shape),
                        )
                    )
                if skip_nonfinite_steps and not torch.isfinite(pred_logits).all().item():
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite pred_logits."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                pred_log_mass, _, _ = _proposal_log_mass_from_logits_map(pred_logits)
                pred_log_mass = pred_log_mass.reshape(pred_log_mass.shape[0], -1)
                target_mass_flat = target_mass.reshape(target_mass.shape[0], -1)
                loss = F.kl_div(pred_log_mass, target_mass_flat, reduction="batchmean") * loss_scale
                if skip_nonfinite_steps and (not torch.isfinite(loss).all().item()):
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite loss."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                has_nonfinite_grad = False
                for param in model.parameters():
                    grad = param.grad
                    if grad is not None and (not torch.isfinite(grad).all().item()):
                        has_nonfinite_grad = True
                        break
                if skip_nonfinite_steps and has_nonfinite_grad:
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite gradients."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                if grad_clip > 0.0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if skip_nonfinite_steps and not torch.isfinite(grad_norm).all().item():
                        skipped_nonfinite_epoch += 1
                        skipped_nonfinite_total += 1
                        if skipped_nonfinite_total <= nonfinite_log_limit:
                            print(
                                f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                                "skipping due to non-finite clipped grad_norm."
                            )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()
                _update_ema_state(model, ema_state, ema_decay)
                global_step += 1

                epoch_loss += loss.item()
                epoch_steps += 1
                if (step + 1) % log_freq == 0:
                    pbar.set_postfix(
                        {
                            "loss": f"{loss.item():.4f}",
                            "lr": f"{_optimizer_lr(optimizer):.3e}",
                            "skip_nf": skipped_nonfinite_epoch,
                        }
                    )

            if epoch_steps > 0:
                epoch_loss /= float(epoch_steps)
            else:
                epoch_loss = float("nan")
                print(
                    f"[Warn][NonFinite] epoch={epoch}: all {steps_per_epoch} steps skipped due to non-finite values."
                )
            if scheduler_cfg["kind"] == "torch" and scheduler_cfg["scheduler"] is not None:
                if isinstance(scheduler_cfg["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if np.isfinite(epoch_loss):
                        scheduler_cfg["scheduler"].step(epoch_loss)
                else:
                    scheduler_cfg["scheduler"].step()
            writer.add_scalar("loss/train", epoch_loss, epoch)
            writer.add_scalar("lr/train", _optimizer_lr(optimizer), epoch)
            writer.add_scalar("train/skipped_nonfinite_steps", skipped_nonfinite_epoch, epoch)
            print(f"Epoch {epoch}: avg loss {epoch_loss:.6f}")
            if skipped_nonfinite_epoch > 0:
                print(
                    f"[Warn][NonFinite] epoch={epoch}: skipped {skipped_nonfinite_epoch} step(s). "
                    f"running_total={skipped_nonfinite_total}"
                )

            if epoch % save_freq == 0:
                ckpt_path = ckpt_dir / f"model_epoch{epoch:04d}.pt"
                ema_state_cpu = None
                if ema_state is not None:
                    ema_state_cpu = {k: v.detach().cpu() for k, v in ema_state.items()}
                torch.save(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "skipped_nonfinite_total": skipped_nonfinite_total,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler_cfg["scheduler"].state_dict()
                        if scheduler_cfg["scheduler"] is not None
                        else None,
                        "ema_state_dict": ema_state_cpu,
                        "meta": {
                            "lr_schedule": scheduler_cfg["mode"],
                            "lr_warmup_steps": scheduler_cfg["warmup_steps"],
                            "min_lr_ratio": scheduler_cfg["min_lr_ratio"],
                            "ema_decay": float(ema_decay),
                            "model_backend": model_backend,
                            "importance_sampling_representation": "discrete_grid",
                            "proposal_domain": proposal_domain,
                            "cap_parameterization": cap_parameterization,
                            "grid_resolution": int(grid_resolution),
                            "map_channels": int(map_channels),
                            "perspective_scale": float(perspective_scale),
                            "train_cell_jitter_samples_per_axis": int(train_cell_jitter_samples_per_axis),
                            "train_cell_jitter_stratified": bool(train_cell_jitter_stratified),
                            "validation_gt_box_filter_samples_per_axis": int(
                                validation_gt_box_filter_samples_per_axis
                            ),
                            "validation_gt_box_filter_samples_per_axis_cfg": int(
                                validation_gt_box_filter_samples_per_axis_cfg
                            ),
                        },
                    },
                    ckpt_path,
                )
                print(f"Saved checkpoint to {ckpt_path}")

            if validation_enabled and (epoch % validation_every == 0):
                model.eval()
                epoch_val_dir = val_dir / f"{epoch:04d}"
                _render_validation(
                    model=model,
                    center=center,
                    radius=sphere_radius,
                    max_distance=max_distance,
                    include_theta_c=include_theta_c,
                    view_distances=validation_distances,
                    num_views=validation_views,
                    hist_res=hist_res,
                    grid_resolution=grid_resolution,
                    chunk_size=val_chunk,
                    model_output_dir=epoch_val_dir,
                    gt_output_dir=gt_dir,
                    device=device,
                    # Recompute GT on the first validation epoch of this run,
                    # even when resuming from a checkpoint with start_epoch > 1.
                    compute_gt=(epoch == start_epoch),
                    scene=scene,
                    distill_ctx=distill_ctx,
                    distill_tile_size=distill_tile_size,
                    ray_tile_size=ray_tile_size,
                    proposal_domain=proposal_domain,
                    cap_parameterization=cap_parameterization,
                    perspective_scale=perspective_scale,
                    map_channels=map_channels,
                    validation_gt_box_filter_samples_per_axis=validation_gt_box_filter_samples_per_axis,
                )
                print(f"Saved validation outputs to {val_dir}")
    finally:
        if writer is not None:
            writer.close()
        _restore_training_log(log_file, stdout_orig, stderr_orig)


if __name__ == "__main__":
    main()
