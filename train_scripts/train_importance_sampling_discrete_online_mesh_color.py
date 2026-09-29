#!/usr/bin/env python
"""
Online color-conditioned discrete-grid distillation for mesh luminaires.

The model is conditioned on a normalized 3D/4D viewpoint descriptor plus a
scalar RGB channel id. The scalar channel id is expanded to one-hot semantics
inside the model. Supervision is a coarse RGB UV image estimated from the
distilled teacher. Loss is configurable: log1p-MSE, relative-L2 in linear
space, plain linear MSE, or target-luminance-weighted linear MSE. The
linear losses use bounded exponentiation for stability while keeping the
residuals in radiance units. The target space is configurable and defaults
to pure radiance in UV space.
"""

import os
import sys
import math
import random
import time
from contextlib import contextmanager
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
from train_scripts.train_importance_sampling_discrete_online_mesh import (
    _build_uv_cell_samples,
    _eval_teacher_rgb_on_grid,
    _lookup_rgb_uv,
    _map_uv_to_dir_and_jacobian,
    _predict_log_map,
    _sample_view_points,
    _teacher_uv_target_from_rgb,
    _upsample_2d_nearest,
    _upsample_hwc_nearest,
)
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
    _save_config_snapshot,
    _set_optimizer_lr,
    _setup_training_log,
    _update_ema_state,
)
from utils.importance_sampling_sphcap import (
    build_condition,
    resolve_cap_parameterization,
    resolve_proposal_domain,
    theta_c_from_point,
)
from utils.utils import (
    bounding_sphere_from_vertices,
    create_optimizer,
    save_exr,
)
from vis_scripts.mitsuba_scripts.render_utils import fibonacci_sphere


def _append_channel_condition(base_condition: torch.Tensor, channel_idx: int) -> torch.Tensor:
    ch = torch.full(
        (int(base_condition.shape[0]), 1),
        float(channel_idx),
        device=base_condition.device,
        dtype=base_condition.dtype,
    )
    return torch.cat([base_condition, ch], dim=1)


def _predict_log1p_rgb_map(model: torch.nn.Module, base_condition: torch.Tensor) -> torch.Tensor:
    preds = []
    for channel_idx in range(3):
        pred = _predict_log_map(model, _append_channel_condition(base_condition, channel_idx))
        if pred.ndim != 4 or int(pred.shape[1]) != 1:
            raise RuntimeError(
                "Color discrete trainer expects each channel-conditioned forward pass to "
                f"return shape (N,1,H,W), got {tuple(pred.shape)} for channel {channel_idx}."
            )
        preds.append(pred)
    return torch.cat(preds, dim=1)


def _timing_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timing_start(enabled: bool):
    if not enabled:
        return None
    _timing_sync()
    return time.perf_counter()


def _timing_stop(timing_accum: dict[str, float] | None, key: str, start_time) -> None:
    if timing_accum is None or start_time is None:
        return
    _timing_sync()
    timing_accum[key] = timing_accum.get(key, 0.0) + (time.perf_counter() - start_time)


def _format_timing_summary(timing_accum: dict[str, float], *, total_time: float) -> str:
    parts = [f"total={total_time:.2f}s"]
    measured = 0.0
    for key in sorted(timing_accum.keys()):
        value = float(timing_accum[key])
        measured += value
        pct = 100.0 * value / max(total_time, 1e-12)
        parts.append(f"{key}={value:.2f}s ({pct:.1f}%)")
    other = max(float(total_time) - measured, 0.0)
    if other > 1e-4:
        pct = 100.0 * other / max(total_time, 1e-12)
        parts.append(f"other={other:.2f}s ({pct:.1f}%)")
    return ", ".join(parts)


def _straight_through_clamp_max(x: torch.Tensor, max_value: torch.Tensor | float) -> torch.Tensor:
    max_t = torch.as_tensor(max_value, device=x.device, dtype=x.dtype)
    return x + (torch.minimum(x, max_t) - x).detach()


def _bounded_expm1_for_linear_loss(
    pred_log1p: torch.Tensor,
    target_linear: torch.Tensor,
    *,
    log_map_max: float,
    log_map_target_margin: float,
    log_map_backward_max: float,
) -> torch.Tensor:
    static_cap = torch.as_tensor(float(log_map_max), device=pred_log1p.device, dtype=pred_log1p.dtype)
    target_cap = torch.log1p(target_linear.detach().amax().clamp_min(0.0)) + float(log_map_target_margin)
    log_cap = torch.minimum(static_cap, target_cap.to(dtype=pred_log1p.dtype))
    pred_log_forward = torch.minimum(pred_log1p, log_cap)
    pred_linear_forward = torch.expm1(pred_log_forward)

    backward_static_cap = torch.as_tensor(
        float(log_map_backward_max),
        device=pred_log1p.device,
        dtype=pred_log1p.dtype,
    )
    backward_cap = torch.minimum(log_cap, backward_static_cap)
    pred_log_backward = _straight_through_clamp_max(pred_log1p, backward_cap)
    pred_linear_backward = torch.expm1(pred_log_backward)
    return pred_linear_forward.detach() + pred_linear_backward - pred_linear_backward.detach()


def _square_with_clipped_error_gradient(
    error: torch.Tensor,
    *,
    error_grad_cap: float,
) -> torch.Tensor:
    if float(error_grad_cap) <= 0.0:
        return error.pow(2)
    error_for_grad = error + (error.clamp(
        min=-float(error_grad_cap),
        max=float(error_grad_cap),
    ) - error).detach()
    sq_forward = error.pow(2)
    sq_backward = error_for_grad.pow(2)
    return sq_forward.detach() + sq_backward - sq_backward.detach()


def _target_luminance_loss_weights(
    target_rgb: torch.Tensor,
    *,
    eps: float,
    floor: float,
    cap: float,
    power: float,
) -> torch.Tensor:
    if target_rgb.ndim != 4:
        raise ValueError(f"Expected target_rgb with shape (N,C,H,W), got {tuple(target_rgb.shape)}.")
    if int(target_rgb.shape[1]) == 3:
        coeffs = torch.as_tensor(
            [0.2126, 0.7152, 0.0722],
            device=target_rgb.device,
            dtype=target_rgb.dtype,
        ).view(1, 3, 1, 1)
        brightness = (target_rgb.detach().clamp_min(0.0) * coeffs).sum(dim=1, keepdim=True)
    else:
        brightness = target_rgb.detach().clamp_min(0.0).mean(dim=1, keepdim=True)
    if float(power) != 1.0:
        brightness = brightness.clamp_min(float(eps)).pow(float(power))
    dims = tuple(range(1, brightness.ndim))
    weights = brightness / brightness.mean(dim=dims, keepdim=True).clamp_min(float(eps))
    if float(floor) > 0.0:
        weights = weights.clamp_min(float(floor))
    if float(cap) > 0.0:
        weights = weights.clamp_max(float(cap))
    return weights / weights.mean(dim=dims, keepdim=True).clamp_min(float(eps))


def _linear_mse_loss_from_log1p(
    pred_log1p: torch.Tensor,
    target_linear: torch.Tensor,
    *,
    loss_mode: str,
    log_map_max: float,
    log_map_target_margin: float,
    log_map_backward_max: float,
    error_grad_cap: float,
    weight_eps: float,
    weight_floor: float,
    weight_cap: float,
    weight_power: float,
) -> torch.Tensor:
    pred_linear = _bounded_expm1_for_linear_loss(
        pred_log1p,
        target_linear,
        log_map_max=float(log_map_max),
        log_map_target_margin=float(log_map_target_margin),
        log_map_backward_max=float(log_map_backward_max),
    )
    sq_error = _square_with_clipped_error_gradient(
        pred_linear - target_linear,
        error_grad_cap=float(error_grad_cap),
    )
    if loss_mode == "target_luma_mse_linear":
        weights = _target_luminance_loss_weights(
            target_linear,
            eps=float(weight_eps),
            floor=float(weight_floor),
            cap=float(weight_cap),
            power=float(weight_power),
        )
        sq_error = sq_error * weights
    return sq_error.mean()


def _state_dict_for_export(
    model: torch.nn.Module,
    ema_state: dict[str, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    state = {}
    current = model.state_dict()
    for name, tensor in current.items():
        if torch.is_tensor(tensor):
            replacement = ema_state.get(name, None) if ema_state is not None else None
            if torch.is_tensor(replacement):
                state[name] = replacement.detach().to(device=tensor.device, dtype=tensor.dtype).clone()
            else:
                state[name] = tensor.detach().clone()
        else:
            state[name] = tensor
    return state


@contextmanager
def _use_model_state_temporarily(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor] | None,
):
    if state_dict is None:
        yield
        return
    original = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(state_dict, strict=True)
    try:
        yield
    finally:
        model.load_state_dict(original, strict=True)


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
    grid_resolution,
    device,
    scene,
    distill_ctx,
    distill_tile_size,
    ray_tile_size,
    train_cell_jitter_samples_per_axis,
    train_cell_jitter_stratified,
    color_target_space,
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
    base_condition = build_condition(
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
    target_rgb = _teacher_uv_target_from_rgb(
        teacher_rgb,
        jac,
        batch_size=int(points.shape[0]),
        grid_resolution=int(grid_resolution),
        samples_per_cell=samples_per_cell,
        map_channels=3,
        target_space=color_target_space,
    )
    target_rgb = torch.nan_to_num(target_rgb, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    return base_condition, target_rgb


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
    color_target_space,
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

        for view_dir in view_dirs:
            view_pos = center + _as_tensor(view_dir, device=device) * view_distance
            theta_c = theta_c_from_point(view_pos[None, :], center, radius)
            base_condition = build_condition(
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

            pred_log1p_rgb = _predict_log1p_rgb_map(model, base_condition).float()
            pred_rgb_grid = torch.expm1(pred_log1p_rgb).clamp(min=0.0)
            pred_rgb = _lookup_rgb_uv(uv01, pred_rgb_grid[0]).view(hist_res, hist_res, 3)
            if color_target_space == "pure_radiance_uv_grid":
                pred_uv = _luminance(pred_rgb * jac_img[..., None]).clamp(min=0.0)
                pred_hist = _luminance(pred_rgb).clamp(min=0.0)
            else:
                pred_uv = _luminance(pred_rgb).clamp(min=0.0)
                pred_hist = pred_uv / jac_img.clamp(min=1e-12)
            pred_uv = pred_uv / pred_uv.sum().clamp(min=1e-12)
            pred_hist = pred_hist / (pred_hist * jac_img).sum().clamp(min=1e-12)

            model_hist_img = pred_hist.detach().cpu().numpy()
            model_hist_images.append(np.repeat(model_hist_img[..., None], 3, axis=2))
            model_uv_img = pred_uv.detach().cpu().numpy()
            model_uv_images.append(np.repeat(model_uv_img[..., None], 3, axis=2))
            model_rgb_uv_images.append(pred_rgb.detach().cpu().numpy())

            teacher_lum = torch.zeros(uv01.shape[0], device=device, dtype=center.dtype)
            teacher_rgb_full = torch.zeros((uv01.shape[0], 3), device=device, dtype=center.dtype) if compute_gt else None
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
                    teacher_rgb = torch.nan_to_num(
                        teacher_rgb,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).clamp(min=0.0)
                    tile_idx = torch.arange(start, end, device=device)
                    tile_hit_idx = tile_idx[hit_mask_t]
                    teacher_lum[tile_hit_idx] = _luminance(teacher_rgb).clamp(min=0.0)
                    if teacher_rgb_full is not None:
                        teacher_rgb_full[tile_hit_idx] = teacher_rgb

                gt_hist = teacher_lum.view(hist_res, hist_res)
                gt_hist = gt_hist / (gt_hist * jac_img).sum().clamp(min=1e-12)
                gt_hist_img = gt_hist.detach().cpu().numpy()
                gt_hist_images.append(np.repeat(gt_hist_img[..., None], 3, axis=2))

                gt_uv = (teacher_lum * jac).view(hist_res, hist_res)
                gt_uv = gt_uv / gt_uv.sum().clamp(min=1e-12)
                gt_uv_img = gt_uv.detach().cpu().numpy()
                gt_uv_images.append(np.repeat(gt_uv_img[..., None], 3, axis=2))

                if color_target_space == "pure_radiance_uv_grid":
                    gt_rgb_uv = teacher_rgb_full.view(hist_res, hist_res, 3)
                else:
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
                    target_space=color_target_space,
                )[0].permute(1, 2, 0).contiguous()
                teacher_uv_grid = torch.nan_to_num(
                    teacher_uv_grid,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).clamp(min=0.0)
                teacher_uv_lum_grid = _luminance(teacher_uv_grid).clamp(min=0.0)

                gt_uv_grid_vis = _upsample_2d_nearest(teacher_uv_lum_grid, hist_res)
                gt_uv_grid_vis = gt_uv_grid_vis / gt_uv_grid_vis.sum().clamp(min=1e-12)
                gt_hist_grid_vis = gt_uv_grid_vis / jac_img.clamp(min=1e-12)
                gt_hist_grid_vis = gt_hist_grid_vis / (gt_hist_grid_vis * jac_img).sum().clamp(min=1e-12)

                gt_hist_grid_img = gt_hist_grid_vis.detach().cpu().numpy()
                gt_hist_gridres_images.append(np.repeat(gt_hist_grid_img[..., None], 3, axis=2))
                gt_uv_grid_img = gt_uv_grid_vis.detach().cpu().numpy()
                gt_uv_gridres_images.append(np.repeat(gt_uv_grid_img[..., None], 3, axis=2))

                gt_rgb_uv_grid_vis = _upsample_hwc_nearest(teacher_uv_grid, hist_res)
                gt_rgb_uv_gridres_images.append(gt_rgb_uv_grid_vis.detach().cpu().numpy())

        rows, cols = _choose_grid_shape(len(model_hist_images))
        save_exr(str(model_output_dir / f"val_model_grid_d{dist_tag}.exr"), _make_image_grid(model_hist_images, rows, cols))
        save_exr(str(model_output_dir / f"val_model_uv_grid_d{dist_tag}.exr"), _make_image_grid(model_uv_images, rows, cols))
        save_exr(str(model_output_dir / f"val_model_rgb_uv_grid_d{dist_tag}.exr"), _make_image_grid(model_rgb_uv_images, rows, cols))
        if compute_gt and gt_hist_images:
            save_exr(str(gt_output_dir / f"val_gt_grid_d{dist_tag}.exr"), _make_image_grid(gt_hist_images, rows, cols))
            save_exr(str(gt_output_dir / f"val_gt_uv_grid_d{dist_tag}.exr"), _make_image_grid(gt_uv_images, rows, cols))
            save_exr(str(gt_output_dir / f"val_gt_rgb_uv_grid_d{dist_tag}.exr"), _make_image_grid(gt_rgb_uv_images, rows, cols))
            if gt_hist_gridres_images:
                save_exr(str(gt_output_dir / f"val_gt_grid_r{gt_grid_res}_d{dist_tag}.exr"), _make_image_grid(gt_hist_gridres_images, rows, cols))
            if gt_uv_gridres_images:
                save_exr(str(gt_output_dir / f"val_gt_uv_grid_r{gt_grid_res}_d{dist_tag}.exr"), _make_image_grid(gt_uv_gridres_images, rows, cols))
            if gt_rgb_uv_gridres_images:
                save_exr(str(gt_output_dir / f"val_gt_rgb_uv_grid_r{gt_grid_res}_d{dist_tag}.exr"), _make_image_grid(gt_rgb_uv_gridres_images, rows, cols))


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
        "channel_conditioning",
    ]
    missing = [key for key in required if not hasattr(args, key)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if int(args.samples_dim) != 2:
        raise ValueError("This discrete color trainer expects samples_dim=2.")

    include_theta_c = bool(getattr(args, "include_theta_c", False))
    expected_cond_dim = 3 + (1 if include_theta_c else 0)
    if int(args.condition_dim) != expected_cond_dim:
        raise ValueError(
            f"condition_dim must be {expected_cond_dim} when include_theta_c={include_theta_c} "
            "(viewpoint conditioning only; channel conditioning is handled separately)."
        )
    if not bool(getattr(args, "channel_conditioning", False)):
        raise ValueError("This discrete color trainer requires channel_conditioning=true.")
    channel_num_classes = int(getattr(args, "channel_num_classes", 3))
    if channel_num_classes != 3:
        raise ValueError(
            f"This discrete color trainer expects channel_num_classes=3, got {channel_num_classes}."
        )

    map_channels = int(getattr(args, "map_channels", 1))
    if map_channels != 1:
        raise ValueError(
            f"This discrete color trainer expects map_channels=1, got {map_channels}."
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
    args.color_target_space = str(
        getattr(args, "color_target_space", "pure_radiance_uv_grid")
    ).strip().lower()
    if args.color_target_space not in {"pure_radiance_uv_grid", "jacobian_weighted_rgb_uv_grid"}:
        raise ValueError(
            f"Unsupported color_target_space '{args.color_target_space}'. "
            "Expected one of {'pure_radiance_uv_grid', 'jacobian_weighted_rgb_uv_grid'}."
        )

    args.loss_mode = str(getattr(args, "loss_mode", "log1p_mse")).strip().lower()
    if args.loss_mode == "mse":
        args.loss_mode = "mse_linear"
    if args.loss_mode in {"target_weighted_mse_linear", "bright_mse_linear"}:
        args.loss_mode = "target_luma_mse_linear"
    if args.loss_mode not in {"log1p_mse", "rel_l2_linear", "mse_linear", "target_luma_mse_linear"}:
        raise ValueError(
            f"Unsupported loss_mode '{args.loss_mode}'. "
            "Expected one of {'log1p_mse', 'rel_l2_linear', 'mse_linear', "
            "'target_luma_mse_linear'} (or alias 'mse')."
        )
    args.rel_l2_eps = float(getattr(args, "rel_l2_eps", 1e-2) or 1e-2)
    if args.rel_l2_eps <= 0.0:
        raise ValueError(f"rel_l2_eps must be > 0, got {args.rel_l2_eps}.")
    args.log_map_max = float(getattr(args, "log_map_max", 20.0) or 20.0)
    if args.log_map_max <= 0.0:
        raise ValueError(f"log_map_max must be > 0, got {args.log_map_max}.")
    args.log_map_target_margin = float(getattr(args, "log_map_target_margin", 2.0) or 2.0)
    if args.log_map_target_margin < 0.0:
        raise ValueError(f"log_map_target_margin must be >= 0, got {args.log_map_target_margin}.")
    args.log_map_backward_max = float(getattr(args, "log_map_backward_max", 2.0) or 2.0)
    if args.log_map_backward_max <= 0.0:
        raise ValueError(f"log_map_backward_max must be > 0, got {args.log_map_backward_max}.")
    args.linear_mse_error_grad_cap = float(getattr(args, "linear_mse_error_grad_cap", 10.0) or 0.0)
    if args.linear_mse_error_grad_cap < 0.0:
        raise ValueError(f"linear_mse_error_grad_cap must be >= 0, got {args.linear_mse_error_grad_cap}.")
    args.linear_mse_weight_eps = float(getattr(args, "linear_mse_weight_eps", 1e-6) or 1e-6)
    if args.linear_mse_weight_eps <= 0.0:
        raise ValueError(f"linear_mse_weight_eps must be > 0, got {args.linear_mse_weight_eps}.")
    args.linear_mse_weight_floor = float(getattr(args, "linear_mse_weight_floor", 0.05))
    if args.linear_mse_weight_floor < 0.0:
        raise ValueError(f"linear_mse_weight_floor must be >= 0, got {args.linear_mse_weight_floor}.")
    args.linear_mse_weight_cap = float(getattr(args, "linear_mse_weight_cap", 20.0) or 0.0)
    if args.linear_mse_weight_cap < 0.0:
        raise ValueError(f"linear_mse_weight_cap must be >= 0, got {args.linear_mse_weight_cap}.")
    args.linear_mse_weight_power = float(getattr(args, "linear_mse_weight_power", 1.0) or 1.0)
    if args.linear_mse_weight_power <= 0.0:
        raise ValueError(f"linear_mse_weight_power must be > 0, got {args.linear_mse_weight_power}.")

    return args


def main():
    args = parse_args()
    seed = int(getattr(args, "seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
    if not bool(getattr(model, "channel_conditioning", getattr(args, "channel_conditioning", False))):
        raise RuntimeError("Loaded model does not have channel_conditioning enabled.")
    if int(getattr(model, "map_channels", int(getattr(args, "map_channels", 1)))) != 1:
        raise RuntimeError("Loaded model must output map_channels=1 for the color discrete trainer.")
    if int(getattr(model, "condition_dim", int(args.condition_dim))) != int(args.condition_dim):
        raise RuntimeError(
            f"Loaded model condition_dim={int(getattr(model, 'condition_dim'))} does not match args.condition_dim={int(args.condition_dim)}."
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

    experiments_dir = getattr(args, "experiments_dir", "experiments")
    run_dir = _make_run_dir(experiments_dir, "is_discrete_online_mesh_color")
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
        writer.add_text("config/loss_mode", str(args.loss_mode), 0)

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
        validation_every = int(getattr(args, "validation_every", 5))
        if validation_every <= 1:
            validation_every = 5
        validation_views = int(getattr(args, "validation_views", 6))
        validation_distances = getattr(args, "validation_distance_multipliers", [1, 5, 10])
        hist_res = int(getattr(args, "validation_hist_res", 256))
        val_chunk = int(getattr(args, "validation_chunk", 262144))
        profile_timing = bool(getattr(args, "profile_timing", False))
        profile_timing_every = max(int(getattr(args, "profile_timing_every", 1) or 1), 1)
        use_ema_for_validation = bool(getattr(args, "ema_for_validation", False))
        use_ema_for_checkpoint = bool(getattr(args, "ema_for_checkpoint", True))
        save_raw_and_ema_checkpoint = bool(getattr(args, "save_raw_and_ema_checkpoint", False))
        compare_ema_validation = bool(getattr(args, "compare_ema_validation", False))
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
        print(
            "Conditioning: "
            f"base_condition_dim={3 + (1 if include_theta_c else 0)}, "
            f"model_condition_dim={int(args.condition_dim)}, "
            f"runtime_condition_dim={int(args.condition_dim) + (1 if bool(getattr(args, 'channel_conditioning', False)) else 0)}, "
            f"channel_conditioning={bool(getattr(args, 'channel_conditioning', False))}"
        )
        if args.loss_mode == "rel_l2_linear":
            print(
                f"[Loss] mode=rel_l2_linear target_space={args.color_target_space} "
                f"eps={args.rel_l2_eps:.6g} log_map_max={args.log_map_max:.6g}"
            )
        elif args.loss_mode == "mse_linear":
            print(
                f"[Loss] mode=mse_linear target_space={args.color_target_space} "
                f"log_map_max={args.log_map_max:.6g} "
                f"log_map_target_margin={args.log_map_target_margin:.6g} "
                f"log_map_backward_max={args.log_map_backward_max:.6g} "
                f"error_grad_cap={args.linear_mse_error_grad_cap:.6g}"
            )
        elif args.loss_mode == "target_luma_mse_linear":
            print(
                f"[Loss] mode=target_luma_mse_linear target_space={args.color_target_space} "
                f"log_map_max={args.log_map_max:.6g} "
                f"log_map_target_margin={args.log_map_target_margin:.6g} "
                f"log_map_backward_max={args.log_map_backward_max:.6g} "
                f"error_grad_cap={args.linear_mse_error_grad_cap:.6g} "
                f"weight_floor={args.linear_mse_weight_floor:.6g} "
                f"weight_cap={args.linear_mse_weight_cap:.6g} "
                f"weight_power={args.linear_mse_weight_power:.6g}"
            )
        else:
            print(f"[Loss] mode=log1p_mse target_space={args.color_target_space}")
        print(
            "[Loss caps] "
            f"log_map_max={float(args.log_map_max):.6g} "
            f"log_map_target_margin={float(args.log_map_target_margin):.6g} "
            f"log_map_backward_max={float(args.log_map_backward_max):.6g} "
            f"linear_mse_error_grad_cap={float(args.linear_mse_error_grad_cap):.6g} "
            f"rel_l2_eps={float(args.rel_l2_eps):.6g} "
            f"linear_mse_weight_eps={float(args.linear_mse_weight_eps):.6g} "
            f"linear_mse_weight_floor={float(args.linear_mse_weight_floor):.6g} "
            f"linear_mse_weight_cap={float(args.linear_mse_weight_cap):.6g} "
            f"linear_mse_weight_power={float(args.linear_mse_weight_power):.6g}"
        )
        cli_overrides = list(getattr(args, "_cli_overrides", []) or [])
        if cli_overrides:
            print("[CLI overrides]")
            for key, value in cli_overrides:
                print(f"  {key} = {value!r}")
        else:
            print("[CLI overrides] (none)")
        print(f"Grid supervision: resolution={grid_resolution}, per-pass map_channels=1")
        print(
            "Coarse-cell training target "
            f"(RGB, target_space={args.color_target_space}, jittered coarse UV image): "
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
        print(
            f"EMA decay: {ema_decay:.6f} "
            f"(validation={use_ema_for_validation}, checkpoint={use_ema_for_checkpoint}, "
            f"compare_validation={compare_ema_validation}, "
            f"save_raw_and_ema_checkpoint={save_raw_and_ema_checkpoint})"
        )
        print(f"Timing profiler: enabled={profile_timing}, every={profile_timing_every}")
        print(f"Stability guards: skip_nonfinite_steps={skip_nonfinite_steps}")
        if resume_from_ckpt:
            print(
                "Resume: "
                f"ckpt={resume_from_ckpt}, "
                f"load_only_model_weights={load_only_model_weights}, "
                f"start_epoch={start_epoch}, "
                f"resumed_epoch={resumed_epoch}, "
                f"global_step={global_step}"
            )

        pbar_stream = stderr_orig if stderr_orig is not None else sys.stderr
        show_pbar = bool(getattr(pbar_stream, "isatty", lambda: False)())

        if start_epoch > n_epochs:
            print(f"Nothing to train: start_epoch={start_epoch} is greater than n_epochs={n_epochs}.")
        for epoch in range(start_epoch, n_epochs + 1):
            epoch_wall_start = _timing_start(profile_timing)
            model.train()
            epoch_loss = 0.0
            epoch_steps = 0
            skipped_nonfinite_epoch = 0
            epoch_timing: dict[str, float] = {}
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

                t_sample = _timing_start(profile_timing)
                base_condition, target_rgb = _sample_training_batch(
                    batch_size=batch_size,
                    center=center,
                    radius=sphere_radius,
                    max_distance=max_distance,
                    include_theta_c=include_theta_c,
                    radius_sampling_mode=radius_sampling_mode,
                    proposal_domain=proposal_domain,
                    cap_parameterization=cap_parameterization,
                    perspective_scale=perspective_scale,
                    grid_resolution=grid_resolution,
                    device=device,
                    scene=scene,
                    distill_ctx=distill_ctx,
                    distill_tile_size=distill_tile_size,
                    ray_tile_size=ray_tile_size,
                    train_cell_jitter_samples_per_axis=train_cell_jitter_samples_per_axis,
                    train_cell_jitter_stratified=train_cell_jitter_stratified,
                    color_target_space=args.color_target_space,
                    overfit_view_dir=getattr(args, "overfit_view_dir", None)
                    if bool(getattr(args, "overfit_enabled", False))
                    else None,
                    overfit_distance_multiplier=getattr(args, "overfit_distance_multiplier", None)
                    if bool(getattr(args, "overfit_enabled", False))
                    else None,
                )
                _timing_stop(epoch_timing if profile_timing else None, "teacher_sample_batch_s", t_sample)
                if skip_nonfinite_steps and (
                    not torch.isfinite(base_condition).all().item()
                    or not torch.isfinite(target_rgb).all().item()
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

                t_forward = _timing_start(profile_timing)
                pred_log1p_rgb = _predict_log1p_rgb_map(model, base_condition)
                if tuple(pred_log1p_rgb.shape) != tuple(target_rgb.shape):
                    raise RuntimeError(
                        "Predicted RGB map shape {pred_shape} does not match target RGB shape {target_shape}.".format(
                            pred_shape=tuple(pred_log1p_rgb.shape),
                            target_shape=tuple(target_rgb.shape),
                        )
                    )
                if skip_nonfinite_steps and not torch.isfinite(pred_log1p_rgb).all().item():
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite pred_log1p_rgb."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if args.loss_mode == "rel_l2_linear":
                    pred_linear = _bounded_expm1_for_linear_loss(
                        pred_log1p_rgb,
                        target_rgb,
                        log_map_max=float(args.log_map_max),
                        log_map_target_margin=float(args.log_map_target_margin),
                        log_map_backward_max=float(args.log_map_backward_max),
                    )
                    denom = pred_linear.detach().pow(2) + float(args.rel_l2_eps)
                    loss = ((pred_linear - target_rgb).pow(2) / denom).mean() * loss_scale
                elif args.loss_mode in {"mse_linear", "target_luma_mse_linear"}:
                    loss = _linear_mse_loss_from_log1p(
                        pred_log1p_rgb,
                        target_rgb,
                        loss_mode=args.loss_mode,
                        log_map_max=float(args.log_map_max),
                        log_map_target_margin=float(args.log_map_target_margin),
                        log_map_backward_max=float(args.log_map_backward_max),
                        error_grad_cap=float(args.linear_mse_error_grad_cap),
                        weight_eps=float(args.linear_mse_weight_eps),
                        weight_floor=float(args.linear_mse_weight_floor),
                        weight_cap=float(args.linear_mse_weight_cap),
                        weight_power=float(args.linear_mse_weight_power),
                    ) * loss_scale
                else:
                    target_log1p_rgb = torch.log1p(target_rgb)
                    loss = F.mse_loss(pred_log1p_rgb, target_log1p_rgb, reduction="mean") * loss_scale
                _timing_stop(epoch_timing if profile_timing else None, "student_forward_loss_s", t_forward)
                if skip_nonfinite_steps and not torch.isfinite(loss).all().item():
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite loss."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue

                t_backward = _timing_start(profile_timing)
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
                _timing_stop(epoch_timing if profile_timing else None, "student_backward_step_s", t_backward)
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
                print(f"[Warn][NonFinite] epoch={epoch}: all {steps_per_epoch} steps skipped due to non-finite values.")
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
                t_ckpt = _timing_start(profile_timing)
                ckpt_path = ckpt_dir / f"model_epoch{epoch:04d}.pt"
                ema_state_cpu = None
                if ema_state is not None:
                    ema_state_cpu = {k: v.detach().cpu() for k, v in ema_state.items()}
                model_state_source = "ema" if (ema_state is not None and use_ema_for_checkpoint) else "raw"
                raw_model_state = None
                ema_model_state = None
                if save_raw_and_ema_checkpoint:
                    raw_model_state = _state_dict_for_export(model, None)
                    ema_model_state = _state_dict_for_export(model, ema_state) if ema_state is not None else None
                    checkpoint_model_state = ema_model_state if model_state_source == "ema" else raw_model_state
                else:
                    checkpoint_model_state = _state_dict_for_export(
                        model,
                        ema_state if model_state_source == "ema" else None,
                    )
                checkpoint_payload = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "skipped_nonfinite_total": skipped_nonfinite_total,
                    "model_state_dict": checkpoint_model_state,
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
                        "importance_sampling_representation": "discrete_grid_color",
                        "proposal_domain": proposal_domain,
                        "cap_parameterization": cap_parameterization,
                        "grid_resolution": int(grid_resolution),
                        "map_channels": 1,
                        "channel_conditioning": True,
                        "channel_num_classes": 3,
                        "loss_mode": args.loss_mode,
                        "target_space": args.color_target_space,
                        "rel_l2_eps": float(args.rel_l2_eps),
                        "log_map_max": float(args.log_map_max),
                        "log_map_target_margin": float(args.log_map_target_margin),
                        "log_map_backward_max": float(args.log_map_backward_max),
                        "linear_mse_error_grad_cap": float(args.linear_mse_error_grad_cap),
                        "linear_mse_weight_eps": float(args.linear_mse_weight_eps),
                        "linear_mse_weight_floor": float(args.linear_mse_weight_floor),
                        "linear_mse_weight_cap": float(args.linear_mse_weight_cap),
                        "linear_mse_weight_power": float(args.linear_mse_weight_power),
                        "perspective_scale": float(perspective_scale),
                        "train_cell_jitter_samples_per_axis": int(train_cell_jitter_samples_per_axis),
                        "train_cell_jitter_stratified": bool(train_cell_jitter_stratified),
                        "validation_gt_box_filter_samples_per_axis": int(validation_gt_box_filter_samples_per_axis),
                        "validation_gt_box_filter_samples_per_axis_cfg": int(validation_gt_box_filter_samples_per_axis_cfg),
                        "ema_for_checkpoint": bool(use_ema_for_checkpoint),
                        "save_raw_and_ema_checkpoint": bool(save_raw_and_ema_checkpoint),
                        "model_state_source": model_state_source,
                        "has_raw_model_state_dict": raw_model_state is not None,
                        "has_ema_model_state_dict": ema_model_state is not None,
                    },
                }
                if save_raw_and_ema_checkpoint:
                    checkpoint_payload["raw_model_state_dict"] = raw_model_state
                    checkpoint_payload["ema_model_state_dict"] = ema_model_state
                torch.save(checkpoint_payload, ckpt_path)
                _timing_stop(epoch_timing if profile_timing else None, "checkpoint_save_s", t_ckpt)
                print(f"Saved checkpoint to {ckpt_path}")

            should_run_validation = (epoch == 1) or (epoch % validation_every == 0)
            if validation_enabled and should_run_validation:
                t_validation = _timing_start(profile_timing)
                epoch_val_dir = val_dir / f"{epoch:04d}"
                validation_jobs = []
                if compare_ema_validation and ema_state is not None:
                    validation_jobs.append(("raw", None))
                    validation_jobs.append(("ema", _state_dict_for_export(model, ema_state)))
                else:
                    eval_state = (
                        _state_dict_for_export(model, ema_state)
                        if (use_ema_for_validation and ema_state is not None)
                        else None
                    )
                    validation_jobs.append(("default", eval_state))

                for variant_name, variant_state in validation_jobs:
                    variant_output_dir = epoch_val_dir if variant_name == "default" else (epoch_val_dir / variant_name)
                    with _use_model_state_temporarily(model, variant_state):
                        model.eval()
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
                            model_output_dir=variant_output_dir,
                            gt_output_dir=gt_dir,
                            device=device,
                            compute_gt=(epoch == start_epoch),
                            scene=scene,
                            distill_ctx=distill_ctx,
                            distill_tile_size=distill_tile_size,
                            ray_tile_size=ray_tile_size,
                            proposal_domain=proposal_domain,
                            cap_parameterization=cap_parameterization,
                            perspective_scale=perspective_scale,
                            color_target_space=args.color_target_space,
                            validation_gt_box_filter_samples_per_axis=validation_gt_box_filter_samples_per_axis,
                        )
                _timing_stop(epoch_timing if profile_timing else None, "validation_s", t_validation)
                print(f"Saved validation outputs to {val_dir}")
            _timing_stop(epoch_timing if profile_timing else None, "epoch_total_s", epoch_wall_start)
            if profile_timing and ((epoch % profile_timing_every) == 0):
                epoch_total = epoch_timing.pop("epoch_total_s", 0.0)
                print(f"[Timing][Epoch {epoch}] {_format_timing_summary(epoch_timing, total_time=epoch_total)}")
    finally:
        if writer is not None:
            writer.close()
        _restore_training_log(log_file, stdout_orig, stderr_orig)


if __name__ == "__main__":
    main()
