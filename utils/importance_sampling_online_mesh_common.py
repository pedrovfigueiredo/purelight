from __future__ import annotations

import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import mitsuba as mi
import numpy as np
import torch
import yaml

from models.distill_torch_tcnn import TorchDistillTCNN, infer_tcnn_input_dim, load_tcnn_config
from utils.transforms_torch import world_to_local_torch
from utils.utils import map_directions_to_2D_torch, map_world_dirs_to_uv_torch, torch_to_dr

LOG_PRED_MAX = 80.0  # Avoid expm1 overflow in float32.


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


def _as_tensor(vec, device, dtype=torch.float32):
    return torch.tensor(vec, device=device, dtype=dtype)


def _make_run_dir(base_dir, tag):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_dir) / f"{timestamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _setup_training_log(run_dir: Path):
    log_path = Path(run_dir) / "training.log"
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    stdout_orig = sys.stdout
    stderr_orig = sys.stderr
    sys.stdout = _TeeStream(stdout_orig, log_file)
    sys.stderr = _TeeStream(stderr_orig, log_file)
    return log_path, log_file, stdout_orig, stderr_orig


def _save_config_snapshot(args, run_dir: Path) -> Path:
    dst_path = Path(run_dir) / "config.yaml"
    cfg_dict = getattr(args, "_config_dict", None)
    if isinstance(cfg_dict, dict) and cfg_dict:
        with open(dst_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_dict, f, sort_keys=False)
        return dst_path

    cfg_path = getattr(args, "cfg_path", None)
    if cfg_path and os.path.isfile(cfg_path):
        shutil.copy2(cfg_path, dst_path)
        return dst_path

    with open(dst_path, "w", encoding="utf-8") as f:
        f.write("# No config payload available.\n")
    return dst_path


def _restore_training_log(log_file, stdout_orig, stderr_orig):
    try:
        if sys.stdout is not None:
            sys.stdout.flush()
        if sys.stderr is not None:
            sys.stderr.flush()
    except Exception:
        pass
    if stdout_orig is not None:
        sys.stdout = stdout_orig
    if stderr_orig is not None:
        sys.stderr = stderr_orig
    if log_file is not None:
        try:
            log_file.close()
        except Exception:
            pass


def _resolve_lr_schedule_mode(args) -> str:
    mode = getattr(args, "lr_schedule", None)
    if mode is None or str(mode).strip() == "":
        mode = getattr(args, "lr_scheduler", "none")
    return str(mode).strip().lower()


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    args,
    *,
    base_lr: float,
    n_epochs: int,
    steps_per_epoch: int,
):
    mode = _resolve_lr_schedule_mode(args)
    warmup_steps = max(0, int(getattr(args, "lr_warmup_steps", 0)))
    lr_min = float(getattr(args, "lr_min", 0.0))

    min_lr_ratio_cfg = getattr(args, "min_lr_ratio", None)
    if min_lr_ratio_cfg is None:
        min_lr_ratio = (lr_min / base_lr) if base_lr > 0.0 else 0.0
    else:
        min_lr_ratio = float(min_lr_ratio_cfg)
    min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)
    if base_lr > 0.0:
        min_lr_ratio = max(min_lr_ratio, min(max(lr_min / base_lr, 0.0), 1.0))

    total_steps = max(1, int(n_epochs) * int(steps_per_epoch))
    scheduler = None
    scheduler_kind = "manual" if mode in {"none", "cosine"} else "torch"

    if mode == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(getattr(args, "lr_factor", 0.5)),
            patience=int(getattr(args, "lr_patience", 0)),
            min_lr=lr_min,
        )
    elif mode == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(int(n_epochs) // 5, 1),
            gamma=float(getattr(args, "lr_factor", 0.5)),
        )
    elif mode not in {"none", "cosine"}:
        raise ValueError(
            f"Unsupported lr schedule mode '{mode}'. "
            "Expected one of {'none','cosine','plateau','step'}."
        )

    return {
        "mode": mode,
        "kind": scheduler_kind,
        "scheduler": scheduler,
        "base_lr": float(base_lr),
        "lr_min": float(lr_min),
        "warmup_steps": int(warmup_steps),
        "min_lr_ratio": float(min_lr_ratio),
        "total_steps": int(total_steps),
    }


def _manual_lr_multiplier(step_idx: int, scheduler_cfg: dict) -> float:
    mode = str(scheduler_cfg.get("mode", "none"))
    warmup_steps = int(scheduler_cfg.get("warmup_steps", 0))
    total_steps = int(scheduler_cfg.get("total_steps", 1))
    min_lr_ratio = float(scheduler_cfg.get("min_lr_ratio", 0.0))

    if warmup_steps > 0 and step_idx < warmup_steps:
        return float(max((step_idx + 1) / warmup_steps, 1e-8))
    if mode == "none":
        return 1.0

    decay_steps = max(total_steps - warmup_steps, 1)
    progress = (step_idx - warmup_steps) / decay_steps
    progress = float(min(max(progress, 0.0), 1.0))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr_value: float) -> None:
    lr_scalar = float(lr_value)
    for group in optimizer.param_groups:
        group["lr"] = lr_scalar


def _optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        return 0.0
    return float(optimizer.param_groups[0].get("lr", 0.0))


def _init_ema_state(model: torch.nn.Module, ema_decay: float) -> dict | None:
    decay = float(ema_decay)
    if not (0.0 < decay < 1.0):
        return None
    state = {}
    for name, tensor in model.state_dict().items():
        if torch.is_tensor(tensor) and tensor.dtype.is_floating_point:
            state[name] = tensor.detach().clone()
    return state


def _update_ema_state(model: torch.nn.Module, ema_state: dict | None, ema_decay: float) -> None:
    if ema_state is None:
        return
    decay = float(ema_decay)
    if not (0.0 < decay < 1.0):
        return
    with torch.no_grad():
        current = model.state_dict()
        for name, ema_tensor in ema_state.items():
            cur = current.get(name, None)
            if cur is None:
                continue
            ema_tensor.mul_(decay).add_(cur.detach(), alpha=(1.0 - decay))


def _restore_training_state_from_ckpt(
    ckpt_path: str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler_cfg: dict,
    ema_state: dict | None,
    steps_per_epoch: int,
    device: torch.device,
    load_only_model_weights: bool,
) -> tuple[int, int, int, int, dict | None]:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"resume_from_ckpt does not exist: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format at {ckpt_path}; expected dict.")

    model_state = ckpt.get("model_state_dict", ckpt.get("state_dict", None))
    if model_state is None:
        raise KeyError(f"Checkpoint {ckpt_path} is missing model_state_dict/state_dict.")
    model.load_state_dict(model_state, strict=True)

    if load_only_model_weights:
        return 1, 0, 0, 0, ema_state

    resumed_epoch = int(ckpt.get("epoch", 0) or 0)
    start_epoch = resumed_epoch + 1

    opt_state = ckpt.get("optimizer_state_dict", None)
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)

    scheduler = scheduler_cfg.get("scheduler", None)
    sched_state = ckpt.get("scheduler_state_dict", None)
    if scheduler is not None and sched_state is not None:
        scheduler.load_state_dict(sched_state)

    global_step = ckpt.get("global_step", None)
    if global_step is None:
        global_step = resumed_epoch * int(steps_per_epoch)
    global_step = int(global_step)

    skipped_nonfinite_total = int(ckpt.get("skipped_nonfinite_total", 0) or 0)

    ema_ckpt = ckpt.get("ema_state_dict", None)
    if ema_ckpt is not None:
        restored_ema = {}
        if isinstance(ema_ckpt, dict):
            if ema_state is None:
                for name, tensor in ema_ckpt.items():
                    if torch.is_tensor(tensor) and tensor.dtype.is_floating_point:
                        restored_ema[name] = tensor.detach().to(device=device)
            else:
                for name, tensor in ema_state.items():
                    src = ema_ckpt.get(name, None)
                    if torch.is_tensor(src) and src.dtype.is_floating_point:
                        restored_ema[name] = src.detach().to(device=device, dtype=tensor.dtype)
                    else:
                        restored_ema[name] = tensor
        if restored_ema:
            ema_state = restored_ema

    return start_epoch, resumed_epoch, global_step, skipped_nonfinite_total, ema_state


def _sample_shell_radii(
    batch_size: int,
    *,
    r_min: torch.Tensor,
    r_max: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    mode: str,
) -> torch.Tensor:
    mode = str(mode).lower()
    if mode == "volume":
        r_min3 = r_min ** 3
        r_max3 = r_max ** 3
        u = torch.rand(batch_size, device=device, dtype=dtype)
        return torch.pow(u * (r_max3 - r_min3) + r_min3, 1.0 / 3.0)
    if mode == "uniform":
        u = torch.rand(batch_size, device=device, dtype=dtype)
        return u * (r_max - r_min) + r_min
    if mode == "log_uniform":
        if torch.any(r_min <= 0):
            raise ValueError("log_uniform radius sampling requires r_min > 0.")
        u = torch.rand(batch_size, device=device, dtype=dtype)
        log_min = torch.log(r_min)
        log_max = torch.log(r_max)
        return torch.exp(u * (log_max - log_min) + log_min)
    raise ValueError(
        f"Unsupported radius_sampling_mode '{mode}'. "
        "Expected one of {'volume', 'uniform', 'log_uniform'}."
    )


def _intersect_scene(
    scene,
    origins_t: torch.Tensor,
    dirs_t: torch.Tensor,
    *,
    allow_empty: bool = False,
):
    total = int(origins_t.shape[0])
    if total == 0:
        empty = torch.zeros((0, 3), device=origins_t.device, dtype=origins_t.dtype)
        empty_mask = torch.zeros((0,), device=origins_t.device, dtype=torch.bool)
        if not allow_empty:
            raise RuntimeError("No rays provided for intersection.")
        return empty_mask, empty, empty

    origins_t = origins_t.contiguous()
    dirs_t = dirs_t.contiguous()

    origins_dr = torch_to_dr(origins_t.T)
    dirs_dr = torch_to_dr(dirs_t.T)

    rays = mi.Ray3f(mi.Point3f(origins_dr), mi.Vector3f(dirs_dr))
    si = scene.ray_intersect(rays)

    hit_mask_t = si.is_valid().torch().clone().to(device=origins_t.device, dtype=torch.bool)
    if not torch.any(hit_mask_t):
        if allow_empty:
            empty = torch.zeros((total, 3), device=origins_t.device, dtype=origins_t.dtype)
            return hit_mask_t, empty, empty
        raise RuntimeError("No ray intersections detected; this should never happen.")

    hit_pos_t = si.p.torch().clone().to(device=origins_t.device, dtype=origins_t.dtype)
    hit_nrm_t = si.n.torch().clone().to(device=origins_t.device, dtype=origins_t.dtype)

    if hit_pos_t.numel() == 3 * total:
        hit_pos_t = hit_pos_t.reshape(3, total).T.contiguous()
    if hit_nrm_t.numel() == 3 * total:
        hit_nrm_t = hit_nrm_t.reshape(3, total).T.contiguous()

    hit_pos_t = torch.nan_to_num(hit_pos_t, nan=0.0, posinf=0.0, neginf=0.0)
    hit_nrm_t = torch.nan_to_num(hit_nrm_t, nan=0.0, posinf=0.0, neginf=0.0)
    hit_nrm_t = hit_nrm_t / (torch.norm(hit_nrm_t, dim=-1, keepdim=True) + 1e-12)
    return hit_mask_t, hit_pos_t, hit_nrm_t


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


def _load_distilled_teacher(
    ckpt_path: str,
    tcnn_config_path: str | None,
    device: torch.device,
    *,
    coords_dir: str | None,
    dir_space: str | None,
):
    ckpt = torch.load(ckpt_path, map_location=device)
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    tcnn_cfg = None
    if tcnn_config_path:
        tcnn_cfg = load_tcnn_config(tcnn_config_path)
    else:
        meta_tcnn_cfg = meta.get("tcnn_config", None) if isinstance(meta, dict) else None
        if isinstance(meta_tcnn_cfg, dict):
            tcnn_cfg = meta_tcnn_cfg
        elif isinstance(meta_tcnn_cfg, str) and meta_tcnn_cfg:
            cfg_candidates = [
                Path(meta_tcnn_cfg),
                Path(ckpt_path).resolve().parent / meta_tcnn_cfg,
                Path.cwd() / meta_tcnn_cfg,
                Path(__file__).resolve().parents[1] / meta_tcnn_cfg,
            ]
            resolved_cfg = None
            for candidate in cfg_candidates:
                if candidate.exists():
                    resolved_cfg = candidate
                    break
            if resolved_cfg is None:
                raise FileNotFoundError(
                    "Could not resolve checkpoint meta tcnn_config='{}' from ckpt '{}'.".format(
                        meta_tcnn_cfg,
                        ckpt_path,
                    )
                )
            tcnn_cfg = load_tcnn_config(str(resolved_cfg))
    if tcnn_cfg is None:
        raise ValueError(
            "Distilled teacher TCNN config is required. Pass distill_tcnn_config or store "
            "'tcnn_config' in checkpoint meta."
        )

    meta_coords_dir = meta.get("coords_dir", None) if isinstance(meta, dict) else None
    meta_dir_space = meta.get("dir_space", None) if isinstance(meta, dict) else None
    inferred_input_dim = infer_tcnn_input_dim(tcnn_cfg)
    if inferred_input_dim is None:
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        for key in ("input_dim", "student_input_dim", "distill_input_dim", "tcnn_input_dim"):
            if key in meta:
                try:
                    inferred_input_dim = int(meta[key])
                except Exception:
                    inferred_input_dim = None
                if inferred_input_dim is not None:
                    break
    if inferred_input_dim is None:
        inferred_input_dim = 7

    input_dim = int(inferred_input_dim)
    if input_dim == 7:
        tcnn_input_mode = "uv2"
    elif input_dim == 9:
        tcnn_input_mode = "xyz3"
    else:
        raise ValueError(
            f"Unsupported distilled teacher input_dim={input_dim}. "
            "Expected 7 (uv2) or 9 (xyz3)."
        )

    net = TorchDistillTCNN(
        tcnn_config=tcnn_cfg,
        input_dim=input_dim,
        output_dim=3,
    ).to(device)

    state_dict = ckpt.get("state_dict", ckpt)
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    net.requires_grad_(False)

    if coords_dir is None:
        coords_dir = meta_coords_dir or "spherical_full"
    elif meta_coords_dir is not None and str(coords_dir) != str(meta_coords_dir):
        print(
            "[Warn][DistillTeacher] coords_dir override differs from checkpoint meta: "
            f"override='{coords_dir}', meta='{meta_coords_dir}'."
        )
    if dir_space is None:
        dir_space = meta_dir_space or "world"
    elif meta_dir_space is not None and str(dir_space) != str(meta_dir_space):
        print(
            "[Warn][DistillTeacher] dir_space override differs from checkpoint meta: "
            f"override='{dir_space}', meta='{meta_dir_space}'."
        )
    return net, coords_dir, dir_space, tcnn_input_mode


def _eval_distilled_radiance(
    net: torch.nn.Module,
    hit_pos: torch.Tensor,
    ray_dirs: torch.Tensor,
    normals: torch.Tensor,
    *,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    shell_center_t: torch.Tensor,
    coords_dir: str,
    dir_space: str,
    tcnn_input_mode: str,
    tile_size: int,
):
    total = int(hit_pos.shape[0])
    if total == 0:
        return torch.zeros((0, 3), device=hit_pos.device, dtype=hit_pos.dtype)

    tile = int(tile_size) if int(tile_size) > 0 else total
    outputs = []
    for start in range(0, total, tile):
        end = min(total, start + tile)
        net_input = _encode_student_inputs(
            hit_pos[start:end],
            ray_dirs[start:end],
            normals[start:end],
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=shell_center_t,
            coords_dir=coords_dir,
            dir_space=dir_space,
            tcnn_input_mode=tcnn_input_mode,
        )
        log_pred = net(net_input).float()
        log_pred = torch.nan_to_num(
            log_pred,
            nan=0.0,
            posinf=LOG_PRED_MAX,
            neginf=-LOG_PRED_MAX,
        )
        log_pred = log_pred.clamp(min=-LOG_PRED_MAX, max=LOG_PRED_MAX)
        pred = torch.expm1(log_pred).clamp(min=0.0)
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        outputs.append(pred)
    return torch.cat(outputs, dim=0)


def _luminance(rgb: torch.Tensor) -> torch.Tensor:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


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
        return 1, num_images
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
