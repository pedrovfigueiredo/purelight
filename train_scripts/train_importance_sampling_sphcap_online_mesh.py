#!/usr/bin/env python
"""
Online importance sampling MVP over a spherical cap with a distilled mesh radiance model.

The model is conditioned on a 3D vector (point - center), normalized by a
maximum allowed distance, and predicts the log probability of a normalized
cap-domain sample over [0, 1]^2 for the visible sphere.

Samples are drawn by picking a point in the volume shell and a direction
uniformly in the cap. Loss and GT are weighted by radiance queried from a
distilled mesh network. Ray hits are computed against the luminaire geometry
using Mitsuba to obtain surface position and normal inputs.
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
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
    resolve_cap_parameterization,
    theta_c_from_point,
)
from utils.transforms_torch import sample_uniform_sphere
from utils.utils import (
    bounding_sphere_from_vertices,
    save_exr,
    create_optimizer
)
from vis_scripts.mitsuba_scripts.render_utils import fibonacci_sphere


def _empty_cuda_cache_for_device(device):
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def _sample_training_batch(
    batch_size,
    center,
    radius,
    max_distance,
    device,
    scene,
    distill_ctx,
    distill_tile_size,
    ray_tile_size,
    miss_resample_attempts=0,
    cap_samples_per_point=1,
    cap_stratified=True,
    radius_sampling_mode="log_uniform",
    include_theta_c=False,
    cap_parameterization="theta",
    overfit_view_dir=None,
    overfit_distance_multiplier=None,
):
    dtype = center.dtype
    if overfit_view_dir is not None and overfit_distance_multiplier is not None:
        view_dir = normalize(_as_tensor(overfit_view_dir, device=device, dtype=dtype))
        view_distance = float(overfit_distance_multiplier) * (2.0 * radius)
        if view_distance > max_distance:
            raise ValueError(
                f"Overfit view distance {view_distance:.4f} exceeds max_distance {max_distance:.4f}"
            )
        point = center + view_dir * view_distance
        point = point[None, :].expand(batch_size, 3)
    else:
        dir_from_center = sample_uniform_sphere(batch_size, device=device, dtype=dtype)
        r_min = torch.as_tensor(radius, device=device, dtype=dtype)
        r_max = torch.as_tensor(max_distance, device=device, dtype=dtype)
        t = _sample_shell_radii(
            batch_size,
            r_min=r_min,
            r_max=r_max,
            device=device,
            dtype=dtype,
            mode=radius_sampling_mode,
        )
        point = center + dir_from_center * t[:, None]

    theta_c = theta_c_from_point(point, center, radius)
    condition = build_condition(
        point,
        center,
        max_distance=max_distance,
        include_theta_c=include_theta_c,
        theta_c=theta_c,
        enforce_max_distance=True,
    )
    cos_theta_c = torch.cos(theta_c).clamp(-1.0, 1.0)
    cap_samples_per_point = max(int(cap_samples_per_point), 1)
    if cap_samples_per_point == 1:
        u1 = torch.rand(batch_size, device=device, dtype=dtype)[:, None]
        u2 = torch.rand(batch_size, device=device, dtype=dtype)[:, None]
    elif cap_stratified:
        idx = torch.arange(cap_samples_per_point, device=device, dtype=dtype)
        u1 = (idx[None, :] + torch.rand(batch_size, cap_samples_per_point, device=device, dtype=dtype)) / cap_samples_per_point
        perm = torch.rand(batch_size, cap_samples_per_point, device=device).argsort(dim=1)
        u2 = (idx[None, :] + torch.rand(batch_size, cap_samples_per_point, device=device, dtype=dtype)) / cap_samples_per_point
        u2 = torch.gather(u2, 1, perm)
    else:
        u1 = torch.rand(batch_size, cap_samples_per_point, device=device, dtype=dtype)
        u2 = torch.rand(batch_size, cap_samples_per_point, device=device, dtype=dtype)

    u1_flat = u1.reshape(-1)
    u2_flat = u2.reshape(-1)
    theta_c_flat = theta_c[:, None].expand(-1, cap_samples_per_point).reshape(-1)
    cos_theta_c_flat = cos_theta_c[:, None].expand(-1, cap_samples_per_point).reshape(-1)

    if cap_parameterization == "disk_concentric":
        # Composite (square->disk concentric o disk->cap Lambert) is area-preserving;
        # uniform [0,1]^2 -> uniform on cap directly. No reparameterization.
        target = torch.stack([u1_flat, u2_flat], dim=-1).clamp(0.0, 1.0)
    else:
        cos_theta = 1.0 - u1_flat * (1.0 - cos_theta_c_flat)
        cos_theta = cos_theta.clamp(-1.0, 1.0)
        theta = torch.arccos(cos_theta)
        if cap_parameterization == "equal_area_square":
            u_theta = u1_flat
        else:
            theta_c_safe = theta_c_flat.clamp(min=1e-8)
            u_theta = theta / theta_c_safe
        u_phi = u2_flat
        target = torch.stack([u_theta, u_phi], dim=-1).clamp(0.0, 1.0)

    axis = center - point
    axis = axis[:, None, :].expand(-1, cap_samples_per_point, -1).reshape(-1, 3)
    point_rep = point[:, None, :].expand(-1, cap_samples_per_point, -1).reshape(-1, 3)
    cond_dim = condition.shape[1]
    condition = condition[:, None, :].expand(-1, cap_samples_per_point, -1).reshape(-1, cond_dim)

    dir_world = cap_uv_to_dir(
        target,
        axis,
        theta_c_flat,
        parameterization=cap_parameterization,
    )

    total = int(dir_world.shape[0])
    hit_mask, hit_pos, hit_nrm = _intersect_scene(
        scene,
        point_rep,
        dir_world,
    )

    # Calculate jacobian for the batch
    jac = cap_uv_jacobian(
        target,
        theta_c_flat,
        parameterization=cap_parameterization,
    )

    # Calculate the exact solid angle A for each sample's spherical cap
    solid_angle = 2.0 * torch.pi * (1.0 - cos_theta_c_flat)

    ray_dir = dir_world
    weight = torch.zeros(total, device=device, dtype=dtype)
    if torch.any(hit_mask):
        with torch.no_grad():
            teacher_rgb = _eval_distilled_radiance(
                distill_ctx["model"],
                hit_pos[hit_mask],
                ray_dir[hit_mask],
                hit_nrm[hit_mask],
                bbox_min_t=distill_ctx["bbox_min_t"],
                bbox_span_t=distill_ctx["bbox_span_t"],
                shell_center_t=distill_ctx["center_t"],
                coords_dir=distill_ctx["coords_dir"],
                dir_space=distill_ctx["dir_space"],
                tcnn_input_mode=distill_ctx["tcnn_input_mode"],
                tile_size=distill_tile_size,
            )
            teacher_rgb = torch.nan_to_num(teacher_rgb, nan=0.0, posinf=0.0, neginf=0.0)
            teacher_lum = _luminance(teacher_rgb)
            weight[hit_mask] = teacher_lum
    return target, condition, weight, jac, solid_angle


@torch.no_grad()
def _render_validation(
    model,
    center,
    radius,
    max_distance,
    include_theta_c,
    view_distances,
    num_views,
    hist_res,
    chunk_size,
    model_output_dir,
    gt_output_dir,
    device,
    compute_gt,
    scene,
    distill_ctx,
    distill_tile_size,
    ray_tile_size,
    save_individual_images=False,
    cap_parameterization="theta",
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

    view_dirs = np.array(fibonacci_sphere(int(num_views)), dtype=np.float32)
    for dist_mult in view_distances:
        view_distance = dist_mult * diameter
        if view_distance > max_distance:
            raise ValueError(
                f"Validation view distance {view_distance:.4f} exceeds max_distance {max_distance:.4f}"
            )
        dist_tag = f"{float(dist_mult):.2f}".replace(".", "p")
        
        # Collect all images for this distance
        model_hist_images = []
        model_uv_images = []
        gt_hist_images = []
        gt_uv_images = []
        
        for view_idx, view_dir in enumerate(view_dirs):
            view_pos = center + _as_tensor(view_dir, device=device) * view_distance
            theta_c = theta_c_from_point(view_pos[None, :], center, radius)[0]
            condition = build_condition(
                view_pos[None, :],
                center,
                max_distance=max_distance,
                include_theta_c=include_theta_c,
                theta_c=theta_c.unsqueeze(0),
                enforce_max_distance=True,
            )[0]
            cap_jac = cap_uv_jacobian(
                uv01,
                theta_c,
                parameterization=cap_parameterization,
            )
            axis = center - view_pos
            dir_world = cap_uv_to_dir(
                uv01,
                axis,
                theta_c,
                parameterization=cap_parameterization,
            )
            view_pos_expand = view_pos[None, :].expand_as(dir_world)

            teacher_lum = torch.zeros(uv01.shape[0], device=device, dtype=center.dtype)
            if compute_gt:
                total = uv01.shape[0]
                for start in range(0, total, chunk_size):
                    end = min(total, start + chunk_size)
                    origins_tile = view_pos_expand[start:end]
                    dirs_tile = dir_world[start:end]
                    hit_mask_t, hit_pos_t_full, hit_nrm_t_full = _intersect_scene(
                        scene,
                        origins_tile,
                        dirs_tile,
                        allow_empty=True,
                    )
                    if not torch.any(hit_mask_t):
                        continue
                    hit_pos_t = hit_pos_t_full[hit_mask_t]
                    hit_nrm_t = hit_nrm_t_full[hit_mask_t]
                    ray_dir_t = dirs_tile[hit_mask_t]
                    teacher_rgb = _eval_distilled_radiance(
                        distill_ctx["model"],
                        hit_pos_t,
                        ray_dir_t,
                        hit_nrm_t,
                        bbox_min_t=distill_ctx["bbox_min_t"],
                        bbox_span_t=distill_ctx["bbox_span_t"],
                        shell_center_t=distill_ctx["center_t"],
                        coords_dir=distill_ctx["coords_dir"],
                        dir_space=distill_ctx["dir_space"],
                        tcnn_input_mode=distill_ctx["tcnn_input_mode"],
                        tile_size=distill_tile_size,
                    )
                    tile_idx = torch.arange(start, end, device=device)
                    teacher_lum[tile_idx[hit_mask_t]] = _luminance(teacher_rgb).clamp(min=0.0)

            # Model PDF evaluated on cap grid
            total = uv01.shape[0]
            probs = torch.zeros(total, device=device, dtype=center.dtype)
            for start in range(0, total, chunk_size):
                end = min(total, start + chunk_size)
                cond_batch = condition[None, :].expand(end - start, -1)
                logp = model(uv01[start:end], c=cond_batch)
                probs[start:end] = logp.exp()
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            model_hist = (probs / cap_jac).view(hist_res, hist_res)
            model_uv = (probs / probs.sum().clamp(min=1e-12)).view(hist_res, hist_res)
            solid_norm = (model_hist * cap_jac.view(hist_res, hist_res)).sum().clamp(min=1e-12)
            model_hist = model_hist / solid_norm

            # Convert to numpy and add to collections
            model_hist_img = model_hist.detach().cpu().numpy()
            model_hist_img = np.repeat(model_hist_img[..., None], 3, axis=2)
            model_hist_images.append(model_hist_img)
            
            model_uv_img = model_uv.detach().cpu().numpy()
            model_uv_img = np.repeat(model_uv_img[..., None], 3, axis=2)
            model_uv_images.append(model_uv_img)

            if compute_gt:
                gt_hist = teacher_lum.view(hist_res, hist_res)
                gt_norm = (gt_hist * cap_jac.view(hist_res, hist_res)).sum().clamp(min=1e-12)
                gt_hist = gt_hist / gt_norm
                gt_hist_img = gt_hist.detach().cpu().numpy()
                gt_hist_img = np.repeat(gt_hist_img[..., None], 3, axis=2)
                gt_hist_images.append(gt_hist_img)

                gt_uv = (teacher_lum * cap_jac).view(hist_res, hist_res)
                gt_uv = gt_uv / gt_uv.sum().clamp(min=1e-12)
                gt_uv_img = gt_uv.detach().cpu().numpy()
                gt_uv_img = np.repeat(gt_uv_img[..., None], 3, axis=2)
                gt_uv_images.append(gt_uv_img)

            # Save individual images if requested
            if save_individual_images:
                model_path = model_output_dir / f"val_model_view{view_idx:03d}_d{dist_tag}.exr"
                save_exr(str(model_path), model_hist_img)

                model_uv_path = model_output_dir / f"val_model_uv_view{view_idx:03d}_d{dist_tag}.exr"
                save_exr(str(model_uv_path), model_uv_img)
                
                if compute_gt:
                    gt_path = gt_output_dir / f"val_gt_view{view_idx:03d}_d{dist_tag}.exr"
                    save_exr(str(gt_path), gt_hist_img)
                    
                    gt_uv_path = gt_output_dir / f"val_gt_uv_view{view_idx:03d}_d{dist_tag}.exr"
                    save_exr(str(gt_uv_path), gt_uv_img)
        
        # Create and save grid images
        rows, cols = _choose_grid_shape(len(model_hist_images))
        
        model_hist_grid = _make_image_grid(model_hist_images, rows, cols)
        model_hist_grid_path = model_output_dir / f"val_model_grid_d{dist_tag}.exr"
        save_exr(str(model_hist_grid_path), model_hist_grid)
        
        model_uv_grid = _make_image_grid(model_uv_images, rows, cols)
        model_uv_grid_path = model_output_dir / f"val_model_uv_grid_d{dist_tag}.exr"
        save_exr(str(model_uv_grid_path), model_uv_grid)
        
        if compute_gt and gt_hist_images:
            gt_hist_grid = _make_image_grid(gt_hist_images, rows, cols)
            gt_hist_grid_path = gt_output_dir / f"val_gt_grid_d{dist_tag}.exr"
            save_exr(str(gt_hist_grid_path), gt_hist_grid)
            
            gt_uv_grid = _make_image_grid(gt_uv_images, rows, cols)
            gt_uv_grid_path = gt_output_dir / f"val_gt_uv_grid_d{dist_tag}.exr"
            save_exr(str(gt_uv_grid_path), gt_uv_grid)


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
    ]
    missing = [key for key in required if not hasattr(args, key)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if int(args.samples_dim) != 2:
        raise ValueError("This MVP expects samples_dim=2.")

    include_theta_c = bool(getattr(args, "include_theta_c", False))
    expected_cond_dim = 3 + (1 if include_theta_c else 0)
    if int(args.condition_dim) != expected_cond_dim:
        raise ValueError(
            f"condition_dim must be {expected_cond_dim} when include_theta_c={include_theta_c}."
        )
    args.cap_parameterization = resolve_cap_parameterization(
        getattr(args, "cap_parameterization", None),
        default="theta",
    )
    args.training_objective = str(
        getattr(args, "training_objective", "kl")
    ).lower()
    if args.training_objective not in {"kl", "chi_square"}:
        raise ValueError(
            f"Unsupported training_objective '{args.training_objective}'. "
            "Expected one of {'kl', 'chi_square'}."
        )

    return args


def main():
    args = parse_args()
    device = torch.device(
        getattr(args, "device", "cuda" if torch.cuda.is_available() else "cpu")
    )

    models_dict = load_models_from_config(args.cfg_path)
    if len(models_dict) != 1:
        raise ValueError("This MVP script supports a single model only.")
    model, _ = list(models_dict.values())[0]
    model = model.to(device)

    distill_ckpt = getattr(args, "distill_ckpt", None)
    distill_tcnn_config = getattr(args, "distill_tcnn_config", None)
    distill_coords_dir = getattr(args, "distill_coords_dir", None)
    distill_dir_space = getattr(args, "distill_dir_space", None)
    distill_tile_size = int(getattr(args, "distill_tile_size", 0) or 0)
    ray_tile_size = int(getattr(args, "ray_tile_size", 0) or 0)
    miss_resample_attempts = int(getattr(args, "miss_resample_attempts", 0) or 0)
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

    experiments_dir = getattr(args, "experiments_dir", "experiments")
    run_dir = _make_run_dir(experiments_dir, "is_sphcap_online_mesh")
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
        validation_save_individual = bool(getattr(args, "validation_save_individual", False))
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
        print(f"Cap parameterization: {args.cap_parameterization}")
        print(f"Radius sampling mode: {radius_sampling_mode}")
        print(f"Training objective: {args.training_objective}")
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

                target, condition, weight, jac, solid_angle = _sample_training_batch(
                    batch_size=batch_size,
                    center=center,
                    radius=sphere_radius,
                    max_distance=max_distance,
                    device=device,
                    scene=scene,
                    distill_ctx=distill_ctx,
                    distill_tile_size=distill_tile_size,
                    ray_tile_size=ray_tile_size,
                    miss_resample_attempts=miss_resample_attempts,
                    cap_samples_per_point=int(getattr(args, "cap_samples_per_point", 1)),
                    cap_stratified=bool(getattr(args, "cap_stratified", True)),
                    radius_sampling_mode=radius_sampling_mode,
                    include_theta_c=include_theta_c,
                    cap_parameterization=args.cap_parameterization,
                    overfit_view_dir=getattr(args, "overfit_view_dir", None)
                    if bool(getattr(args, "overfit_enabled", False))
                    else None,
                    overfit_distance_multiplier=getattr(args, "overfit_distance_multiplier", None)
                    if bool(getattr(args, "overfit_enabled", False))
                    else None,
                )
                if skip_nonfinite_steps and (
                    not torch.isfinite(target).all().item()
                    or not torch.isfinite(condition).all().item()
                    or not torch.isfinite(weight).all().item()
                ):
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite target/condition/weight."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    target = condition = weight = jac = solid_angle = None
                    _empty_cuda_cache_for_device(device)
                    continue

                log_pdf = model(target, c=condition)
                if skip_nonfinite_steps and not torch.isfinite(log_pdf).all().item():
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite log_pdf."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    log_pdf = target = condition = weight = jac = solid_angle = None
                    _empty_cuda_cache_for_device(device)
                    continue
                
                if args.training_objective == "kl":
                    w_norm = weight / weight.mean().clamp(min=1e-6)
                    loss = -(log_pdf * w_norm).mean() * loss_scale
                elif args.training_objective == "chi_square":
                    q_uv = torch.exp(log_pdf.detach()).clamp(min=1e-12)
                    
                    # Chi-Square coefficient: (L^2 * J * A) / q_uv
                    coeff = (weight.square() * jac * solid_angle) / q_uv
                    
                    coeff_norm = coeff / coeff.mean().clamp(min=1e-6)
                    loss = -(log_pdf * coeff_norm).mean() * loss_scale
                else:
                    raise ValueError(f"Unsupported training_objective '{args.training_objective}'.")

                if skip_nonfinite_steps and (not torch.isfinite(loss).all().item()):
                    skipped_nonfinite_epoch += 1
                    skipped_nonfinite_total += 1
                    if skipped_nonfinite_total <= nonfinite_log_limit:
                        print(
                            f"[Warn][NonFinite] epoch={epoch} step={step + 1}: "
                            "skipping due to non-finite loss."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss = log_pdf = target = condition = weight = jac = solid_angle = None
                    _empty_cuda_cache_for_device(device)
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
                    loss = log_pdf = target = condition = weight = jac = solid_angle = None
                    _empty_cuda_cache_for_device(device)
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
                        grad_norm = loss = log_pdf = target = condition = weight = jac = solid_angle = None
                        _empty_cuda_cache_for_device(device)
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
                    save_individual_images=validation_save_individual,
                    cap_parameterization=args.cap_parameterization,
                )
                print(f"Saved validation outputs to {val_dir}")
    finally:
        if writer is not None:
            writer.close()
        _restore_training_log(log_file, stdout_orig, stderr_orig)


if __name__ == "__main__":
    main()
