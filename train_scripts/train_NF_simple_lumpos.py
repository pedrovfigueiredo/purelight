#!/usr/bin/env python
"""
Simplified online training script for Normalizing Flows.
Directional model conditions on luminaire intersection positions (normalized to [-1, 1]).

Key simplifications:
- Only supports online training (no offline H5 files)
- No multiprocessing: each GPU generates its own training data
- Simple per-GPU buffer that refills when empty
- Uses Mitsuba GPU backend directly (no CPU conversions)
- All transformations done in PyTorch on GPU
"""

import os
import sys
import time


def _isolate_rank_cuda_visible_devices() -> None:
    """Make each local distributed process see only its assigned physical GPU.

    Dr.Jit initializes CUDA state very early and can keep using the first visible
    GPU even when Torch is later bound to a rank-local device. Isolating
    CUDA_VISIBLE_DEVICES before CUDA-backed imports gives Torch, Accelerate,
    Mitsuba, and Dr.Jit a single consistent logical device per process.
    """
    disabled = os.environ.get("FLOWMATCHING_DISABLE_RANK_CUDA_ISOLATION", "").lower()
    if disabled in {"1", "true", "yes", "on"}:
        return

    local_rank_text = os.environ.get("LOCAL_RANK")
    if local_rank_text in {None, "", "-1"}:
        return

    try:
        original_local_rank = int(local_rank_text)
    except ValueError:
        return
    if original_local_rank < 0:
        return

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible_devices:
        entries = [entry.strip() for entry in visible_devices.split(",") if entry.strip()]
        if len(entries) <= 1:
            return
        if original_local_rank >= len(entries):
            raise RuntimeError(
                f"LOCAL_RANK={original_local_rank} cannot select from "
                f"CUDA_VISIBLE_DEVICES={visible_devices!r}."
            )
        selected_device = entries[original_local_rank]
    else:
        selected_device = str(original_local_rank)

    os.environ.setdefault("FLOWMATCHING_ORIGINAL_LOCAL_RANK", str(original_local_rank))
    os.environ.setdefault("FLOWMATCHING_ORIGINAL_CUDA_VISIBLE_DEVICES", visible_devices)
    os.environ["FLOWMATCHING_RANK_CUDA_ISOLATED"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = selected_device
    os.environ["LOCAL_RANK"] = "0"


_isolate_rank_cuda_visible_devices()

import torch
import numpy as np
from contextlib import contextmanager
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
from pathlib import Path
from datetime import datetime

SPHERE_RADIUS_SHELL_MULTIPLIER = 1.0 + 1e-3

# Ensure repository root is on sys.path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from accelerate import Accelerator
from accelerate.utils import broadcast
from tqdm import tqdm

from configs.config_namespace import RequiredArgs, load_models_from_config, is_multi_model_config, load_yaml, parse_yaml_args
from models.distill_torch_tcnn import (
    TorchDistillTCNNChannelOneHot,
    infer_tcnn_input_dim,
    load_tcnn_config,
)
from utils.simple_gpu_buffer import SimpleGPUBuffer
from utils.utils import (
    bounding_sphere_from_vertices,
    compute_ray_sphere_intersection_torch,
    kdir_from_coords_torch,
    map_world_dirs_to_uv_torch,
    map_directions_to_dual_disk_orthographic_torch,
    map_directions_to_2D_torch,
    resolve_online_sample_scheme,
    resolve_dir_frame_mode,
    save_exr,
)

# Import Mitsuba
import mitsuba as mi

# Global log file handle
log_file_handle = None


def _is_primary_process(accelerator=None) -> bool:
    if accelerator is None:
        return True
    return int(getattr(accelerator, "process_index", 0)) == 0


def log_print(message, accelerator=None):
    """Print message to both stdout and log file (if specified)"""
    if accelerator and not _is_primary_process(accelerator):
        return
    print(message)
    if log_file_handle:
        log_file_handle.write(f"{message}\n")
        log_file_handle.flush()


def log_tqdm_write(message, accelerator=None):
    """Write message using tqdm.write and to log file (if specified)"""
    if accelerator and not _is_primary_process(accelerator):
        return
    tqdm.write(message)
    if log_file_handle:
        log_file_handle.write(f"{message}\n")
        log_file_handle.flush()


def update_config_yaml(cfg_save_path, L_int_tensor=None, checkpoint_path=None, model_name=None):
    """Update the config YAML file with current L_int values and latest checkpoint path
    
    Args:
        cfg_save_path: Path to the config YAML file
        L_int_tensor: Tensor with L_int values (optional)
        checkpoint_path: Path to the checkpoint file (optional)
        model_name: For multi-model configs, the name of the model subdirectory (optional)
    """
    import yaml
    try:
        # Read current config
        with open(cfg_save_path, 'r') as f:
            cfg = yaml.safe_load(f)
        
        if cfg is None:
            cfg = {}
        
        # Update L_int under data section (convert tensor to list for YAML serialization)
        if L_int_tensor is not None:
            if 'data' not in cfg:
                cfg['data'] = {}
            cfg['data']['L_int'] = [float(L_int_tensor[0].item()), 
                                     float(L_int_tensor[1].item()), 
                                     float(L_int_tensor[2].item())]
        
        # Update latest checkpoint path with relative path under visualization section
        if checkpoint_path is not None:
            # Convert to relative path: ckpts/<name.pt> or ckpts/<model_name>/<name.pt>
            checkpoint_name = os.path.basename(checkpoint_path)
            if model_name:
                relative_ckpt_path = f"ckpts/{model_name}/{checkpoint_name}"
            else:
                relative_ckpt_path = f"ckpts/{checkpoint_name}"
            if 'visualization' not in cfg:
                cfg['visualization'] = {}
            cfg['visualization']['ckpt_path'] = relative_ckpt_path
        
        # Write updated config
        with open(cfg_save_path, 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    except Exception as e:
        print(f"Warning: failed to update config: {e}")


def create_model_config_yaml(base_cfg_dict, model_name, model_cfg, save_path):
    """Create a per-model config YAML file by replacing the 'models' section with a single 'model' section.
    
    Args:
        base_cfg_dict: The original config dictionary (with 'models' section)
        model_name: Name of the model
        model_cfg: The specific model's config dictionary
        save_path: Path to save the new config file
    """
    import yaml
    import copy
    
    # Deep copy the base config
    new_cfg = copy.deepcopy(base_cfg_dict)
    
    # Remove 'models' section and replace with 'model'
    if 'models' in new_cfg:
        del new_cfg['models']
    new_cfg['model'] = model_cfg
    
    # Ensure parent directory exists
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write the new config
    with open(save_path, 'w') as f:
        yaml.dump(new_cfg, f, default_flow_style=False, sort_keys=False)
    
    return save_path


def _resolve_cfg_relative_path(path_value: str, cfg_path: str | None = None) -> str:
    """Resolve a config path with robust fallbacks.

    Resolution order for relative paths:
    1) current working directory
    2) directory of cfg_path
    3) repository root
    4) repository root / configs
    """
    raw = str(path_value or "").strip()
    if not raw:
        return raw

    candidate_paths = []
    p = Path(raw)
    if p.is_absolute():
        candidate_paths.append(p)
    else:
        candidate_paths.append(Path.cwd() / p)
        if cfg_path:
            candidate_paths.append(Path(cfg_path).resolve().parent / p)
        candidate_paths.append(Path(repo_root) / p)
        candidate_paths.append(Path(repo_root) / "configs" / p)

    seen = set()
    for cand in candidate_paths:
        cand_resolved = cand.resolve()
        key = str(cand_resolved)
        if key in seen:
            continue
        seen.add(key)
        if cand_resolved.exists():
            return key

    # Keep backward-compatible default (relative to the provided config path).
    if not p.is_absolute() and cfg_path:
        return str((Path(cfg_path).resolve().parent / p).resolve())
    return str(p.resolve() if not p.is_absolute() else p)


def create_optimizer(model, args):
    """Create an optimizer for the given model based on args.
    
    Args:
        model: The model to optimize
        args: Namespace containing optimizer configuration
    
    Returns:
        Tuple of (optimizer, lr) - the optimizer and the actual learning rate used
    """
    lr = float(args.lr)
    
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr, betas=(0.9, 0.999),
            eps=1e-8, weight_decay=5e-4,
            amsgrad=True
        )
    elif args.optimizer == "prodigy":
        from prodigyopt import Prodigy
        lr = float(getattr(args, "prodigy_lr", 1.0))
        optimizer = Prodigy(model.parameters(), lr=lr, weight_decay=5e-4)
    elif args.optimizer == "lion":
        from lion_pytorch import Lion
        lr = lr / 3.0  # Adjust learning rate for Lion
        weight_decay = 5e-4 * 3.0
        optimizer = Lion(model.parameters(), lr=lr, weight_decay=weight_decay, use_triton=False)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    return optimizer, lr


def _resolve_lr_schedule_mode(args) -> str:
    mode = getattr(args, "lr_schedule", None)
    if mode is None:
        mode = getattr(args, "lr_scheduler", "none")
    mode = str(mode).strip().lower()
    return mode if mode else "none"


def _scale_step_count_by_world_size(steps: int, world_size: int) -> int:
    steps = max(0, int(steps))
    world_size = max(1, int(world_size))
    if steps == 0:
        return 0
    return max(1, int(np.ceil(float(steps) / float(world_size))))


def _scale_ema_decay_by_world_size(ema_decay: float, world_size: int) -> float:
    decay = float(ema_decay)
    world_size = max(1, int(world_size))
    if not (0.0 < decay < 1.0):
        return decay
    # Keep EMA smoothing roughly stable in terms of "seen samples" as world size changes.
    return float(decay ** world_size)


def create_scheduler(optimizer, args):
    """Create a learning rate scheduler for the given optimizer.
    
    Args:
        optimizer: The optimizer
        args: Namespace containing scheduler configuration
    
    Returns:
        The scheduler, or None if no scheduler is configured
    """
    scheduler = None
    mode = _resolve_lr_schedule_mode(args)
    if mode in {"none", "cosine"}:
        # "none"/"cosine" are handled with the lightweight per-step scheduler below.
        return None
    if args.optimizer == "prodigy":
        return None  # Keep Prodigy behavior simple/explicit.
    if mode == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(getattr(args, "lr_factor", 0.5)),
            patience=int(getattr(args, "lr_patience", 10)),
            min_lr=float(getattr(args, "lr_min", 1e-6)),
        )
        return scheduler
    raise ValueError(f"Unsupported lr schedule mode '{mode}'. Expected one of {{none, cosine, plateau}}.")


def _create_scheduler_config(args, world_size: int = 1) -> dict:
    mode = _resolve_lr_schedule_mode(args)
    warmup_steps_base = max(0, int(getattr(args, "lr_warmup_steps", 0)))
    warmup_steps = _scale_step_count_by_world_size(warmup_steps_base, world_size)
    if hasattr(args, "min_lr_ratio"):
        min_lr_ratio = float(getattr(args, "min_lr_ratio"))
    else:
        lr_min = float(getattr(args, "lr_min", 0.0))
        lr_base = float(getattr(args, "lr", 0.0))
        min_lr_ratio = (lr_min / lr_base) if lr_base > 0.0 else 0.0
    min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)
    if mode not in {"none", "cosine", "plateau"}:
        raise ValueError(
            f"Unsupported lr schedule mode '{mode}'. Expected one of {{none, cosine, plateau}}."
        )
    return {
        "mode": mode,
        "warmup_steps": warmup_steps,
        "warmup_steps_base": warmup_steps_base,
        "world_size": max(1, int(world_size)),
        "min_lr_ratio": min_lr_ratio,
    }


def _lr_scale_at_step(step: int, total_steps: int, scheduler_cfg: dict) -> float:
    mode = str(scheduler_cfg.get("mode", "none")).lower()
    warmup_steps = int(scheduler_cfg.get("warmup_steps", 0))
    min_lr_ratio = float(scheduler_cfg.get("min_lr_ratio", 0.1))
    if mode == "plateau":
        return 1.0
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


def _init_ema_state(model: torch.nn.Module, ema_decay: float) -> dict | None:
    decay = float(ema_decay)
    if not (0.0 < decay < 1.0):
        return None
    return _clone_state_dict(model.state_dict())


def _update_ema_state(model: torch.nn.Module, ema_state: dict | None, ema_decay: float) -> None:
    if ema_state is None:
        return
    decay = float(ema_decay)
    if not (0.0 < decay < 1.0):
        return
    with torch.no_grad():
        current = model.state_dict()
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
def _use_models_state_temporarily(models_by_name: dict[str, torch.nn.Module], state_by_name: dict | None):
    if not state_by_name:
        yield
        return
    originals = {name: _clone_state_dict(model.state_dict()) for name, model in models_by_name.items()}
    for name, model in models_by_name.items():
        state = state_by_name.get(name, None)
        if state is not None:
            model.load_state_dict(state, strict=True)
    try:
        yield
    finally:
        for name, model in models_by_name.items():
            model.load_state_dict(originals[name], strict=True)



def get_training_mode(samples_dim, condition_dim):
    """Determine the training mode based on samples and condition dimensions.
    
    Args:
        samples_dim: Dimension of the samples (2, 3, or 4)
        condition_dim: Dimension of the condition (0, 2, 3, 5, or 6)
    
    Returns:
        String indicating the training mode
    """
    if samples_dim == 2 and condition_dim in (3, 5, 6):
        return "conditional_2D"
    else:
        raise ValueError(
            "train_NF_simple_lumpos only supports directional conditional models: "
            "samples_dim=2 with condition_dim in (3, 5, 6). "
            f"Got samples_dim={samples_dim}, condition_dim={condition_dim}."
        )


def _extract_condition_base(batch, condition_dim):
    condition = batch['ray_pos_lum']  # (N, 3) in [-1, 1]
    cond_dim = int(condition_dim) if condition_dim is not None else 3
    use_normals_uv = cond_dim == 5
    use_normals_vec = cond_dim == 6
    if use_normals_uv or use_normals_vec:
        normal = batch.get('ray_normal_lum')
        if normal is None:
            raise RuntimeError("ray_normal_lum missing from GPU buffer; update SimpleGPUBuffer.")
        if use_normals_uv:
            normal_uv = map_directions_to_2D_torch(
                ray_dir=normal,
                coords_dir="spherical_full",
                is_dir_local=True,
            )
            condition = torch.cat([condition, normal_uv], dim=-1)
        else:
            normal_norm = normal / (torch.norm(normal, dim=-1, keepdim=True) + 1e-12)
            condition = torch.cat([condition, normal_norm], dim=-1)
    return condition


def prepare_batch_for_model(
    batch,
    training_mode,
    channel_conditioning,
    condition_dim=None,
    *,
    dir_mode: str = "standard",
    hemisphere_conditioning: bool = False,
    hemisphere_base_dim: int | None = None,
):
    """Prepare target samples and conditions from batch based on training mode.
    
    Args:
        batch: Dictionary containing ray data
        training_mode: String indicating the training mode
        channel_conditioning: Whether to use channel conditioning
        condition_dim: Optional condition dimension from the model config (e.g., 3, 5, or 6)
    
    Returns:
        Tuple of (target_samples, condition, aux) tensors/dict
    """
    aux = {}
    if training_mode == "conditional_2D":
        condition = _extract_condition_base(batch, condition_dim)
        cond_flow_base = condition
        if dir_mode == "dual_disk_orthographic":
            ray_dir_world = batch.get('ray_dir_3d')
            normal = batch.get('ray_normal_lum')
            if ray_dir_world is None:
                raise RuntimeError("ray_dir_3d missing from GPU buffer; dual_disk_orthographic requires world directions.")
            if normal is None:
                raise RuntimeError("ray_normal_lum missing from GPU buffer; update SimpleGPUBuffer.")
            target_samples, hem = map_directions_to_dual_disk_orthographic_torch(
                ray_dir_world=ray_dir_world,
                normal_world=normal,
            )
            hem_f = hem.to(dtype=cond_flow_base.dtype).unsqueeze(-1)
            hem_dim = int(hemisphere_base_dim) if hemisphere_base_dim is not None else int(condition_dim)
            cond_hem_base = _extract_condition_base(batch, hem_dim)
            aux["hemisphere_label"] = hem
            aux["hemisphere_condition_base"] = cond_hem_base
            if hemisphere_conditioning:
                condition = torch.cat([condition, hem_f], dim=-1)
        else:
            target_samples = batch['ray_dir']  # (N, 2)
    else:
        raise ValueError(
            "train_NF_simple_lumpos only supports conditional_2D training mode. "
            f"Got {training_mode}."
        )
    
    if channel_conditioning:
        ch_mask = batch['ch_mask']  # (N, 1)
        aux["ch_mask"] = ch_mask
        if condition is not None:
            condition = torch.cat([condition, ch_mask], dim=-1)
        else:
            condition = ch_mask
    
    # Convert to [0, 1]
    target_samples = (target_samples * 0.5) + 0.5
    
    return target_samples, condition, aux


def migrate_old_checkpoint(state_dict):
    """Migrate old checkpoint keys to new format.
    
    Old format: samples_encoding.*, condition_encoding.*
    New format: encoding.encodings.0.*, encoding.encodings.1.*
    
    Some old checkpoints may have BOTH formats due to duplicate module registration.
    In that case, we prefer the composite format (encoding.encodings.*) and skip the direct keys.
    """
    new_state_dict = {}
    key_mapping = {}
    skipped_keys = []
    
    # First pass: check which composite keys already exist
    existing_composite_samples = any(k.startswith('encoding.encodings.0.') for k in state_dict.keys())
    existing_composite_cond = any(k.startswith('encoding.encodings.1.') for k in state_dict.keys())
    
    for key, value in state_dict.items():
        new_key = key
        
        # If direct key and composite already exists, skip the direct one
        if key.startswith('samples_encoding.'):
            if existing_composite_samples:
                skipped_keys.append(key)
                continue  # Skip - composite key exists
            new_key = key.replace('samples_encoding.', 'encoding.encodings.0.', 1)
            key_mapping[key] = new_key
        elif key.startswith('condition_encoding.'):
            if existing_composite_cond:
                skipped_keys.append(key)
                continue  # Skip - composite key exists
            new_key = key.replace('condition_encoding.', 'encoding.encodings.1.', 1)
            key_mapping[key] = new_key
        
        new_state_dict[new_key] = value
    
    if key_mapping:
        print(f"Migrated {len(key_mapping)} checkpoint keys from old format:")
        for old_key, new_key in key_mapping.items():
            print(f"  {old_key} -> {new_key}")
    
    if skipped_keys:
        print(f"Skipped {len(skipped_keys)} duplicate keys (composite format already present):")
        for key in skipped_keys:
            print(f"  {key}")
    
    return new_state_dict


def _resolve_hemisphere_base_dim(condition_dim: int, hem_tcnn_cfg: dict | None) -> int:
    inferred_dim = infer_tcnn_input_dim(hem_tcnn_cfg) if hem_tcnn_cfg is not None else None
    if inferred_dim is not None:
        base_dim = int(inferred_dim) - 3  # subtract RGB one-hot dims
        if base_dim in (5, 6):
            return base_dim
        raise ValueError(
            "Hemisphere TCNN input dim must be 8 or 9 (base 5/6 + RGB one-hot 3). "
            f"Resolved input_dim={inferred_dim} (base_dim={base_dim})."
        )
    dim = int(condition_dim)
    if dim in (5, 6):
        return dim
    raise ValueError(
        "Could not infer hemisphere base dim from TCNN config and flow condition_dim is invalid. "
        f"Got condition_dim={dim}."
    )


def _build_hemisphere_net_input(cond_base: torch.Tensor, ch_scalar: torch.Tensor) -> torch.Tensor:
    cond01 = torch.clamp((cond_base * 0.5) + 0.5, 0.0, 1.0)
    return torch.cat([cond01, ch_scalar], dim=-1)


def _log_prob_hemisphere(
    hemisphere_net: torch.nn.Module,
    cond_base: torch.Tensor,
    ch_scalar: torch.Tensor,
    hemisphere_label: torch.Tensor,
) -> torch.Tensor:
    inp = _build_hemisphere_net_input(cond_base, ch_scalar)
    logits = hemisphere_net(inp).squeeze(-1)
    p_aligned = torch.sigmoid(logits)
    hem = hemisphere_label.long()
    p = torch.where(hem == 0, p_aligned, 1.0 - p_aligned)
    return torch.log(torch.clamp(p, min=1e-8))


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


def _draw_dot(image: np.ndarray, x: int, y: int, *, radius: int = 2):
    if image.ndim != 3 or image.shape[2] < 3:
        return
    h, w, _ = image.shape
    if x < 0 or x >= w or y < 0 or y >= h:
        return
    val = float(np.max(image))
    if not np.isfinite(val) or val <= 0:
        val = 1.0
    color = np.array([val, 0.0, 0.0], dtype=image.dtype)
    y0 = max(0, y - radius)
    y1 = min(h, y + radius + 1)
    x0 = max(0, x - radius)
    x1 = min(w, x + radius + 1)
    image[y0:y1, x0:x1, :3] = color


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


def _resolve_validation_camera_model(camera_model: str | None) -> str:
    model = str(camera_model or "orthographic").strip().lower()
    if model in {"ortho", "orthographic"}:
        return "orthographic"
    if model in {"persp", "perspective"}:
        return "perspective"
    raise ValueError(
        f"Unsupported validation_camera_model '{camera_model}'. "
        "Expected 'orthographic' or 'perspective'."
    )


def _build_validation_ray_grid(
    *,
    camera_model: str,
    origin: np.ndarray,
    forward: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    px_jitter: np.ndarray,
    py_jitter: np.ndarray,
    ortho_width: float,
    ortho_height: float,
    width: int,
    height: int,
    shell_radius_sq: float,
    fov: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if camera_model == "orthographic":
        offset_x = px_jitter * float(ortho_width)
        offset_y = py_jitter * float(ortho_height)
        in_sphere = (offset_x * offset_x + offset_y * offset_y) <= float(shell_radius_sq)

        offsets = offset_x[..., None] * right.reshape(1, 1, 3) + offset_y[..., None] * up.reshape(1, 1, 3)
        origins = origin.reshape(1, 1, 3) + offsets
        dirs = np.broadcast_to(forward.reshape(1, 1, 3), origins.shape)
        return origins.astype(np.float32, copy=False), dirs.astype(np.float32, copy=False), in_sphere

    fov_rad = np.deg2rad(float(fov))
    if not np.isfinite(fov_rad) or fov_rad <= 0.0 or fov_rad >= np.pi:
        raise ValueError(f"validation_fov must be in (0, 180) degrees for perspective validation. Got {fov}.")
    half_height = np.tan(0.5 * fov_rad)
    half_width = half_height * (float(width) / float(height))
    offset_x = px_jitter * (2.0 * half_width)
    offset_y = py_jitter * (2.0 * half_height)

    dirs = (
        forward.reshape(1, 1, 3)
        + offset_x[..., None] * right.reshape(1, 1, 3)
        + offset_y[..., None] * up.reshape(1, 1, 3)
    )
    dirs = dirs / (np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12)
    origins = np.broadcast_to(origin.reshape(1, 1, 3), dirs.shape)
    in_sphere = np.ones((int(height), int(width)), dtype=bool)
    return origins.astype(np.float32, copy=False), dirs.astype(np.float32, copy=False), in_sphere


def _sphere_bbox_from_params(center: np.ndarray, radius: float):
    center = np.asarray(center, dtype=np.float32).reshape(3)
    extent = np.array([radius, radius, radius], dtype=np.float32)
    bbox_min = center - extent
    bbox_max = center + extent
    return bbox_min, bbox_max


def _render_fibonacci_validation(
    *,
    epoch: int,
    output_dir: str,
    scene,
    device: torch.device,
    sphere_center_t: torch.Tensor,
    sphere_center_np: np.ndarray,
    sphere_radius: float,
    bbox_min_t: torch.Tensor,
    bbox_max_t: torch.Tensor,
    coords_pos: str,
    coords_dir: str,
    L_int: torch.Tensor,
    models: dict,
    training_modes: dict,
    model_channel_conditioning: dict,
    model_hemisphere_conditioning: dict | None = None,
    hemisphere_nets: dict | None = None,
    model_condition_dims: dict | None = None,
    model_hemisphere_base_dims: dict | None = None,
    eval_tile_size: int,
    num_views: int,
    height: int,
    width: int,
    ortho_scale: float,
    camera_radius: float | None,
    camera_model: str = "orthographic",
    fov: float = 60.0,
    ray_tile_size: int = 65536,
    mask_with_scene_intersect: bool = True,
    dir_world_space: bool = False,
    dir_frame_mode: str = "shell",
    px_grid_in: np.ndarray | None = None,
    spp: int = 1,
    seed: int = 0,
    use_epoch_seed: bool = False,
    render_dir_maps: bool = True,
    fixed_points: bool = True,
    save_channel_exrs: bool = False,
    save_cos_map: bool = False,
    px_camera_model: str | None = None,
):
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    dir_frame_mode = resolve_dir_frame_mode(dir_frame_mode, default="shell")

    sphere_center_np = np.asarray(sphere_center_np, dtype=np.float32).reshape(3)
    center_t = sphere_center_t.to(device=device, dtype=torch.float32)
    bbox_min_t = bbox_min_t.to(device=device, dtype=torch.float32)
    bbox_max_t = bbox_max_t.to(device=device, dtype=torch.float32)
    bbox_span = bbox_max_t - bbox_min_t
    bbox_span = torch.where(bbox_span == 0, torch.ones_like(bbox_span), bbox_span)
    radius = float(sphere_radius)
    shell_radius = radius

    if camera_radius is None:
        camera_radius = shell_radius * 2.0
    camera_radius = float(camera_radius)
    camera_model = _resolve_validation_camera_model(camera_model)
    if px_grid_in is not None and px_camera_model is not None:
        resolved_px_camera_model = _resolve_validation_camera_model(px_camera_model)
        if resolved_px_camera_model != camera_model:
            print(
                "[Validation][Warn] Ignoring validation_px_exr because it was declared as "
                f"camera_model={resolved_px_camera_model}, but validation_camera_model={camera_model}. "
                "Generate a matching p(x) EXR or set validation_px_camera_model to the correct value."
            )
            px_grid_in = None

    ortho_width, ortho_height = _resolve_ortho_extents(shell_radius, int(width), int(height), float(ortho_scale))
    shell_radius_sq = shell_radius * shell_radius

    model_key_cond_dir = None
    for name, mode in training_modes.items():
        if mode != "conditional_2D":
            raise RuntimeError(
                "train_NF_simple_lumpos only supports conditional_2D models in validation. "
                f"Found mode {mode} for model {name}."
            )
        if model_key_cond_dir is None:
            model_key_cond_dir = name
        else:
            raise RuntimeError(
                "train_NF_simple_lumpos expects a single conditional_2D model for validation."
            )

    if model_key_cond_dir is None:
        raise RuntimeError("No conditional_2D model found for validation.")

    use_cond_only = True
    models_in_use = [models[model_key_cond_dir]]

    need_lum_pos = True
    cond_dir_dim = None
    if model_key_cond_dir is not None and model_condition_dims is not None:
        cond_dir_dim = model_condition_dims.get(model_key_cond_dir, None)
    flow_use_normals_uv = int(cond_dir_dim) == 5 if cond_dir_dim is not None else False
    flow_use_normals_vec = int(cond_dir_dim) == 6 if cond_dir_dim is not None else False
    flow_use_normals = flow_use_normals_uv or flow_use_normals_vec

    dual_disk_mode = str(coords_dir).lower() == "dual_disk_orthographic"
    apply_cosine_correction = bool(dir_world_space) and (not dual_disk_mode)
    if dual_disk_mode:
        if cond_dir_dim is None or int(cond_dir_dim) not in (5, 6):
            raise RuntimeError(
                f"dual_disk_orthographic validation requires condition_dim in {{5,6}}. Got {cond_dir_dim}."
            )

    hemisphere_net = None
    hem_base_dim = None
    use_hemisphere_cond = False
    if model_key_cond_dir is not None and model_hemisphere_conditioning is not None:
        use_hemisphere_cond = bool(model_hemisphere_conditioning.get(model_key_cond_dir, False))
    if dual_disk_mode:
        if not use_hemisphere_cond:
            raise RuntimeError("dual_disk_orthographic requires hemisphere_conditioning=True in the flow model.")
        if hemisphere_nets is None:
            raise RuntimeError("dual_disk_orthographic validation requires hemisphere_nets.")
        hemisphere_net = hemisphere_nets.get(model_key_cond_dir, None)
        if hemisphere_net is None:
            raise RuntimeError(f"Missing hemisphere network for model '{model_key_cond_dir}'.")
        if model_hemisphere_base_dims is None:
            raise RuntimeError("dual_disk_orthographic validation requires model_hemisphere_base_dims.")
        hem_base_dim = model_hemisphere_base_dims.get(model_key_cond_dir, None)
        if hem_base_dim is None or int(hem_base_dim) not in (5, 6):
            raise RuntimeError(
                f"Invalid hemisphere base dim for model '{model_key_cond_dir}': {hem_base_dim}."
            )
    hem_use_normals_uv = int(hem_base_dim) == 5 if hem_base_dim is not None else False
    hem_use_normals_vec = int(hem_base_dim) == 6 if hem_base_dim is not None else False
    hem_use_normals = hem_use_normals_uv or hem_use_normals_vec

    restore_training_flags = [m.training for m in models_in_use]
    for m in models_in_use:
        m.eval()
    hem_restore_training = None
    if hemisphere_net is not None:
        hem_restore_training = hemisphere_net.training
        hemisphere_net.eval()

    view_dirs = np.array(_fibonacci_sphere(int(num_views)), dtype=np.float32)
    view_dirs = view_dirs / (np.linalg.norm(view_dirs, axis=1, keepdims=True) + 1e-12)
    view_origins = sphere_center_np[None, :] + view_dirs * camera_radius

    px = (np.arange(int(width), dtype=np.float32) + 0.5) / float(width) - 0.5
    py = 0.5 - (np.arange(int(height), dtype=np.float32) + 0.5) / float(height)
    px_grid_local, py_grid_local = np.meshgrid(px, py)
    pixel_idx_grid = np.arange(int(height) * int(width), dtype=np.int32).reshape(int(height), int(width))

    images = []
    images_pw = [] if model_key_cond_dir is not None else None
    images_phem = [] if (model_key_cond_dir is not None and dual_disk_mode) else None
    images_cos = [] if (model_key_cond_dir is not None and apply_cosine_correction) else None
    images_pw_points = [] if model_key_cond_dir is not None else None
    dir_maps_omega = [] if (model_key_cond_dir is not None and render_dir_maps) else None
    dir_maps_w = [] if (model_key_cond_dir is not None and render_dir_maps) else None

    rng_seed = int(seed) + int(epoch) if bool(use_epoch_seed) else int(seed)
    rng = np.random.RandomState(rng_seed)

    try:
        for view_id in range(int(num_views)):
            origin = view_origins[view_id].astype(np.float32)
            target = sphere_center_np.astype(np.float32)
            forward, right, up = _build_camera_basis(origin, target)

            chosen_pixel = None
            chosen_pos = None
            chosen_normal = None
            seen_hits = 0
            rng_points = np.random.RandomState(int(seed) + int(view_id)) if fixed_points else rng

            img_accum = np.zeros((int(height) * int(width), 3), dtype=np.float32)
            img_pw_accum = np.zeros_like(img_accum) if images_pw is not None else None
            img_phem_accum = np.zeros_like(img_accum) if images_phem is not None else None
            img_cos_accum = np.zeros_like(img_accum) if images_cos is not None else None
            spp = max(int(spp), 1)

            for spp_idx in range(spp):
                if fixed_points and spp_idx == 0:
                    jitter_x = np.zeros((int(height), int(width)), dtype=np.float32)
                    jitter_y = np.zeros((int(height), int(width)), dtype=np.float32)
                else:
                    jitter_x = (rng.rand(int(height), int(width)).astype(np.float32) - 0.5) / float(width)
                    jitter_y = (rng.rand(int(height), int(width)).astype(np.float32) - 0.5) / float(height)
                px_jitter = px_grid_local + jitter_x
                py_jitter = py_grid_local + jitter_y
                origins, dirs, in_sphere = _build_validation_ray_grid(
                    camera_model=camera_model,
                    origin=origin,
                    forward=forward,
                    right=right,
                    up=up,
                    px_jitter=px_jitter,
                    py_jitter=py_jitter,
                    ortho_width=ortho_width,
                    ortho_height=ortho_height,
                    width=int(width),
                    height=int(height),
                    shell_radius_sq=shell_radius_sq,
                    fov=float(fov),
                )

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
                img_pw_flat = np.zeros_like(img_flat) if images_pw is not None else None
                img_phem_flat = np.zeros_like(img_flat) if images_phem is not None else None
                img_cos_flat = np.zeros_like(img_flat) if images_cos is not None else None

                for start in range(0, total_rays, tile):
                    end = min(total_rays, start + tile)
                    origins_tile = origins_flat[start:end]
                    dirs_tile = dirs_flat[start:end]
                    pixel_tile = pixel_idx_flat[start:end]

                    lum_pos_np = None
                    lum_n_np = None
                    if mask_with_scene_intersect or need_lum_pos:
                        rays = mi.Ray3f(mi.Point3f(origins_tile.T), mi.Vector3f(dirs_tile.T))
                        si = scene.ray_intersect(rays)
                        hit_mask = np.array(si.is_valid(), dtype=bool)
                        if not np.any(hit_mask):
                            continue
                        origins_tile = origins_tile[hit_mask]
                        dirs_tile = dirs_tile[hit_mask]
                        pixel_tile = pixel_tile[hit_mask]
                        if need_lum_pos:
                            lum_pos_np = np.array(si.p).T.astype(np.float32)[hit_mask]
                            lum_n_np = np.array(si.n).T.astype(np.float32)[hit_mask]
                            lum_n_np = lum_n_np / (np.linalg.norm(lum_n_np, axis=1, keepdims=True) + 1e-12)

                            if spp_idx == 0:
                                hit_pixels = pixel_tile
                                num_hits = int(hit_pixels.shape[0])
                                if num_hits > 0:
                                    replace_prob = num_hits / float(seen_hits + num_hits)
                                    if chosen_pixel is None or rng_points.rand() < replace_prob:
                                        pick = int(rng_points.randint(0, num_hits))
                                        chosen_pixel = int(hit_pixels[pick])
                                        chosen_pos = lum_pos_np[pick]
                                        chosen_normal = lum_n_np[pick]
                                    seen_hits += num_hits

                    origins_t = torch.from_numpy(origins_tile).to(device=device, dtype=torch.float32)
                    dirs_t = torch.from_numpy(dirs_tile).to(device=device, dtype=torch.float32)

                    t_enter = compute_ray_sphere_intersection_torch(
                        origins_t,
                        dirs_t,
                        center_t,
                        radius,
                        return_first_intersection=True,
                    )
                    valid = torch.isfinite(t_enter) & (t_enter > 0.0)
                    if not torch.any(valid):
                        continue

                    hit_pos = origins_t[valid] + t_enter[valid].unsqueeze(-1) * dirs_t[valid]
                    hit_dir = dirs_t[valid]
                    pixel_valid = pixel_tile[valid.detach().cpu().numpy()]

                    lum_pos_norm = None
                    cond_flow_base = None
                    cond_hem_base = None
                    lum_n_t = None
                    if need_lum_pos:
                        lum_pos_t = torch.from_numpy(lum_pos_np).to(device=device, dtype=torch.float32)
                        lum_pos_t = lum_pos_t[valid]
                        lum_pos_norm = (lum_pos_t - bbox_min_t) / bbox_span
                        lum_pos_norm = torch.clamp(lum_pos_norm, 0.0, 1.0)
                        lum_pos_norm = lum_pos_norm * 2.0 - 1.0
                        cond_flow_base = lum_pos_norm
                        cond_hem_base = lum_pos_norm
                        if lum_n_np is None:
                            raise RuntimeError("Surface normals missing for conditional validation.")
                        lum_n_t = torch.from_numpy(lum_n_np).to(device=device, dtype=torch.float32)
                        lum_n_t = lum_n_t[valid]
                        if flow_use_normals or hem_use_normals:
                            lum_n_unit = lum_n_t / (torch.norm(lum_n_t, dim=-1, keepdim=True) + 1e-12)
                            if flow_use_normals:
                                if flow_use_normals_uv:
                                    flow_normal_uv = map_directions_to_2D_torch(
                                        ray_dir=lum_n_unit,
                                        coords_dir="spherical_full",
                                        is_dir_local=True,
                                    )
                                    cond_flow_base = torch.cat([lum_pos_norm, flow_normal_uv], dim=-1)
                                else:
                                    cond_flow_base = torch.cat([lum_pos_norm, lum_n_unit], dim=-1)
                            if hem_use_normals:
                                if hem_use_normals_uv:
                                    hem_normal_uv = map_directions_to_2D_torch(
                                        ray_dir=lum_n_unit,
                                        coords_dir="spherical_full",
                                        is_dir_local=True,
                                    )
                                    cond_hem_base = torch.cat([lum_pos_norm, hem_normal_uv], dim=-1)
                                else:
                                    cond_hem_base = torch.cat([lum_pos_norm, lum_n_unit], dim=-1)

                    hem_valid = None
                    if dual_disk_mode:
                        if lum_n_t is None:
                            raise RuntimeError("Surface normals missing for dual_disk_orthographic validation.")
                        dir_uv, hem_valid = map_directions_to_dual_disk_orthographic_torch(
                            ray_dir_world=hit_dir,
                            normal_world=lum_n_t,
                        )
                    else:
                        dir_uv = map_world_dirs_to_uv_torch(
                            ray_dir_world=hit_dir,
                            coords_dir=coords_dir,
                            dir_world_space=dir_world_space,
                            dir_frame_mode=dir_frame_mode,
                            ray_pos_shell=hit_pos,
                            shell_center=center_t,
                            normal_world=lum_n_t,
                        )

                    cos_term = None
                    if apply_cosine_correction:
                        view_dir = -hit_dir / (torch.norm(hit_dir, dim=-1, keepdim=True) + 1e-12)
                        if lum_n_t is None:
                            raise RuntimeError("Surface normals missing for cosine correction.")
                        lum_n_unit = lum_n_t / (torch.norm(lum_n_t, dim=-1, keepdim=True) + 1e-12)
                        cos_term = torch.sum(view_dir * lum_n_unit, dim=-1)
                        cos_term = torch.clamp(cos_term.abs(), min=1e-6)
                        inv_cos_term = 1.0 / (cos_term + 1e-6)
                    Kdir = kdir_from_coords_torch(dir_uv, coords_dir)
                    Kdir = torch.clamp(Kdir, min=1e-6)

                    if img_cos_flat is not None:
                        inv_cos_np = inv_cos_term.detach().cpu().numpy().astype(np.float32)
                        img_cos_flat[pixel_valid] = inv_cos_np[:, None]

                    p_w_given_x = None
                    p_hem_given_x = None
                    if model_key_cond_dir is not None:
                        model_c = models[model_key_cond_dir]
                        ch_cond = bool(model_channel_conditioning.get(model_key_cond_dir, False))

                        samples_cond = (dir_uv * 0.5) + 0.5
                        if cond_flow_base is None:
                            raise RuntimeError("Missing luminaire position or normal for conditional PDF.")
                        if dual_disk_mode:
                            if hem_valid is None:
                                raise RuntimeError("Missing hemisphere labels in dual_disk_orthographic mode.")
                            cond_flow = torch.cat(
                                [cond_flow_base, hem_valid.to(dtype=cond_flow_base.dtype).unsqueeze(-1)],
                                dim=-1,
                            )
                        else:
                            cond_flow = cond_flow_base
                        total = samples_cond.shape[0]
                        tile_size = int(eval_tile_size) if int(eval_tile_size) > 0 else int(total)

                        if not ch_cond:
                            log_prob_list = []
                            for start_i in range(0, int(total), tile_size):
                                end_i = min(int(total), start_i + tile_size)
                                with torch.no_grad():
                                    log_prob_cond = model_c.log_prob(
                                        x=samples_cond[start_i:end_i], c=cond_flow[start_i:end_i]
                                    )
                                log_prob_list.append(log_prob_cond)
                            log_prob = torch.cat(log_prob_list, dim=0)
                            p_w_given_x = log_prob.exp() / Kdir
                            p_w_given_x = p_w_given_x.unsqueeze(-1)
                        else:
                            log_prob_ch_list = []
                            for ch in range(3):
                                log_prob_list = []
                                for start_i in range(0, int(total), tile_size):
                                    end_i = min(int(total), start_i + tile_size)
                                    ch_cond_vec = torch.full(
                                        (end_i - start_i, 1),
                                        float(ch),
                                        device=device,
                                        dtype=samples_cond.dtype,
                                    )
                                    cond_dir = torch.cat([cond_flow[start_i:end_i], ch_cond_vec], dim=-1)
                                    with torch.no_grad():
                                        log_prob_cond = model_c.log_prob(
                                            x=samples_cond[start_i:end_i], c=cond_dir
                                        )
                                    log_prob_list.append(log_prob_cond)
                                log_prob_ch_list.append(torch.cat(log_prob_list, dim=0))
                            log_prob = torch.stack(log_prob_ch_list, dim=-1)
                            p_w_given_x = log_prob.exp() / Kdir.unsqueeze(-1)

                        if dual_disk_mode:
                            if hemisphere_net is None:
                                raise RuntimeError("Missing hemisphere network for dual_disk_orthographic.")
                            if cond_hem_base is None:
                                raise RuntimeError("Missing hemisphere conditioning features for dual-disk mode.")
                            if not ch_cond:
                                # Fallback: evaluate with channel 0 and broadcast to RGB.
                                ch0 = torch.zeros((total, 1), device=device, dtype=cond_hem_base.dtype)
                                log_phem = _log_prob_hemisphere(
                                    hemisphere_net,
                                    cond_base=cond_hem_base,
                                    ch_scalar=ch0,
                                    hemisphere_label=hem_valid,
                                )
                                phem = log_phem.exp().unsqueeze(-1).repeat(1, 3)
                            else:
                                phem_list = []
                                for ch in range(3):
                                    ch_vec = torch.full((total, 1), float(ch), device=device, dtype=cond_hem_base.dtype)
                                    log_phem = _log_prob_hemisphere(
                                        hemisphere_net,
                                        cond_base=cond_hem_base,
                                        ch_scalar=ch_vec,
                                        hemisphere_label=hem_valid,
                                    )
                                    phem_list.append(log_phem.exp())
                                phem = torch.stack(phem_list, dim=-1)
                            p_hem_given_x = phem
                            p_w_given_x = p_w_given_x * phem

                        if p_w_given_x.shape[-1] == 1:
                            p_w_given_x = p_w_given_x.repeat(1, 3)

                    if img_pw_flat is not None and p_w_given_x is not None:
                        img_pw_flat[pixel_valid] = p_w_given_x.detach().cpu().numpy().astype(np.float32)
                    if img_phem_flat is not None and p_hem_given_x is not None:
                        img_phem_flat[pixel_valid] = p_hem_given_x.detach().cpu().numpy().astype(np.float32)

                    if p_w_given_x is None:
                        raise RuntimeError("Conditional PDF was not computed for visualization.")
                    radiance = p_w_given_x

                    if apply_cosine_correction and cos_term is not None:
                        radiance = radiance / (cos_term.unsqueeze(-1) + 1e-6)
                    radiance_np = radiance.detach().cpu().numpy().astype(np.float32)
                    img_flat[pixel_valid] = radiance_np

                img_accum += img_flat
                if images_pw is not None and img_pw_flat is not None:
                    img_pw_accum += img_pw_flat
                if images_phem is not None and img_phem_flat is not None:
                    img_phem_accum += img_phem_flat
                if images_cos is not None and img_cos_flat is not None:
                    img_cos_accum += img_cos_flat

            img_accum /= float(spp)
            images.append(img_accum.reshape(int(height), int(width), 3))
            if images_pw is not None and img_pw_accum is not None:
                img_pw_accum /= float(spp)
                images_pw.append(img_pw_accum.reshape(int(height), int(width), 3))
                highlight = img_pw_accum.reshape(int(height), int(width), 3).copy()
                if chosen_pixel is not None:
                    y = chosen_pixel // int(width)
                    x = chosen_pixel % int(width)
                    _draw_dot(highlight, int(x), int(y), radius=2)
                images_pw_points.append(highlight)
            if images_phem is not None and img_phem_accum is not None:
                img_phem_accum /= float(spp)
                images_phem.append(img_phem_accum.reshape(int(height), int(width), 3))
            if images_cos is not None and img_cos_accum is not None:
                img_cos_accum /= float(spp)
                images_cos.append(img_cos_accum.reshape(int(height), int(width), 3))

            if render_dir_maps and model_key_cond_dir is not None:
                missing_normal = (flow_use_normals or hem_use_normals) and chosen_normal is None
                if chosen_pos is None or missing_normal:
                    zero_map = np.zeros((int(height), int(width), 3), dtype=np.float32)
                    dir_maps_omega.append(zero_map)
                    dir_maps_w.append(zero_map.copy())
                else:
                    model_c = models[model_key_cond_dir]
                    ch_cond = bool(model_channel_conditioning.get(model_key_cond_dir, False))

                    dir_u = (np.arange(int(width), dtype=np.float32) + 0.5) / float(width) * 2.0 - 1.0
                    dir_v = 1.0 - (np.arange(int(height), dtype=np.float32) + 0.5) / float(height) * 2.0
                    dir_u_grid, dir_v_grid = np.meshgrid(dir_u, dir_v)
                    dir_uv = np.stack([dir_u_grid, dir_v_grid], axis=-1).reshape(-1, 2)

                    dir_uv_t = torch.from_numpy(dir_uv).to(device=device, dtype=torch.float32)
                    samples_cond = (dir_uv_t * 0.5) + 0.5
                    total = samples_cond.shape[0]
                    tile_size = int(eval_tile_size) if int(eval_tile_size) > 0 else int(total)

                    lum_pos_t = torch.from_numpy(chosen_pos.reshape(1, 3)).to(device=device, dtype=torch.float32)
                    lum_pos_norm = (lum_pos_t - bbox_min_t) / bbox_span
                    lum_pos_norm = torch.clamp(lum_pos_norm, 0.0, 1.0)
                    lum_pos_norm = lum_pos_norm * 2.0 - 1.0
                    cond_flow_base = lum_pos_norm
                    cond_hem_base = lum_pos_norm
                    if flow_use_normals or hem_use_normals:
                        lum_n_t = torch.from_numpy(chosen_normal.reshape(1, 3)).to(device=device, dtype=torch.float32)
                        lum_n_unit = lum_n_t / (torch.norm(lum_n_t, dim=-1, keepdim=True) + 1e-12)
                        if flow_use_normals:
                            if flow_use_normals_uv:
                                flow_normal_uv = map_directions_to_2D_torch(
                                    ray_dir=lum_n_unit,
                                    coords_dir="spherical_full",
                                    is_dir_local=True,
                                )
                                cond_flow_base = torch.cat([lum_pos_norm, flow_normal_uv], dim=-1)
                            else:
                                cond_flow_base = torch.cat([lum_pos_norm, lum_n_unit], dim=-1)
                        if hem_use_normals:
                            if hem_use_normals_uv:
                                hem_normal_uv = map_directions_to_2D_torch(
                                    ray_dir=lum_n_unit,
                                    coords_dir="spherical_full",
                                    is_dir_local=True,
                                )
                                cond_hem_base = torch.cat([lum_pos_norm, hem_normal_uv], dim=-1)
                            else:
                                cond_hem_base = torch.cat([lum_pos_norm, lum_n_unit], dim=-1)

                    if not ch_cond:
                        log_prob_list = []
                        for start_i in range(0, int(total), tile_size):
                            end_i = min(int(total), start_i + tile_size)
                            cond_tile_base = cond_flow_base.expand(end_i - start_i, -1)
                            if dual_disk_mode:
                                hem0 = torch.zeros((end_i - start_i, 1), device=device, dtype=cond_tile_base.dtype)
                                cond_tile = torch.cat([cond_tile_base, hem0], dim=-1)
                            else:
                                cond_tile = cond_tile_base
                            with torch.no_grad():
                                log_prob_cond = model_c.log_prob(
                                    x=samples_cond[start_i:end_i], c=cond_tile
                                )
                            log_prob_list.append(log_prob_cond)
                        log_prob = torch.cat(log_prob_list, dim=0)
                    else:
                        log_prob_ch_list = []
                        for ch in range(3):
                            log_prob_list = []
                            for start_i in range(0, int(total), tile_size):
                                end_i = min(int(total), start_i + tile_size)
                                ch_cond_vec = torch.full(
                                    (end_i - start_i, 1),
                                    float(ch),
                                    device=device,
                                    dtype=samples_cond.dtype,
                                )
                                cond_tile_base = cond_flow_base.expand(end_i - start_i, -1)
                                if dual_disk_mode:
                                    hem0 = torch.zeros((end_i - start_i, 1), device=device, dtype=cond_tile_base.dtype)
                                    cond_tile_base = torch.cat([cond_tile_base, hem0], dim=-1)
                                cond_tile = torch.cat(
                                    [cond_tile_base, ch_cond_vec],
                                    dim=-1,
                                )
                                with torch.no_grad():
                                    log_prob_cond = model_c.log_prob(
                                        x=samples_cond[start_i:end_i], c=cond_tile
                                    )
                                log_prob_list.append(log_prob_cond)
                            log_prob_ch_list.append(torch.cat(log_prob_list, dim=0))
                        log_prob = torch.stack(log_prob_ch_list, dim=-1)

                    Kdir = kdir_from_coords_torch(dir_uv_t, coords_dir)
                    Kdir = torch.clamp(Kdir, min=1e-6)
                    if log_prob.ndim == 1:
                        probs_omega = log_prob.exp().unsqueeze(-1)
                    else:
                        probs_omega = log_prob.exp()
                    if dual_disk_mode and hemisphere_net is not None:
                        total_dir = int(samples_cond.shape[0])
                        if not ch_cond:
                            ch0 = torch.zeros((total_dir, 1), device=device, dtype=cond_hem_base.dtype)
                            hem0 = torch.zeros((total_dir,), device=device, dtype=torch.long)
                            log_phem = _log_prob_hemisphere(hemisphere_net, cond_hem_base.expand(total_dir, -1), ch0, hem0)
                            probs_omega = probs_omega * log_phem.exp().unsqueeze(-1)
                        else:
                            phem_list = []
                            hem0 = torch.zeros((total_dir,), device=device, dtype=torch.long)
                            for ch in range(3):
                                ch_vec = torch.full((total_dir, 1), float(ch), device=device, dtype=cond_hem_base.dtype)
                                log_phem = _log_prob_hemisphere(
                                    hemisphere_net,
                                    cond_hem_base.expand(total_dir, -1),
                                    ch_vec,
                                    hem0,
                                )
                                phem_list.append(log_phem.exp())
                            phem = torch.stack(phem_list, dim=-1)
                            probs_omega = probs_omega * phem

                    probs_w = probs_omega / Kdir.unsqueeze(-1)
                    if probs_omega.shape[-1] == 1:
                        probs_omega = probs_omega.repeat(1, 3)
                    if probs_w.shape[-1] == 1:
                        probs_w = probs_w.repeat(1, 3)
                    dir_img_omega = probs_omega.reshape(int(height), int(width), 3).detach().cpu().numpy().astype(np.float32)
                    dir_img_w = probs_w.reshape(int(height), int(width), 3).detach().cpu().numpy().astype(np.float32)
                    dir_maps_omega.append(dir_img_omega)
                    dir_maps_w.append(dir_img_w)

    finally:
        for model_obj, was_training in zip(models_in_use, restore_training_flags):
            model_obj.train(bool(was_training))
        if hemisphere_net is not None and hem_restore_training is not None:
            hemisphere_net.train(bool(hem_restore_training))

    rows, cols = _choose_grid_shape(len(images))
    grid = _make_image_grid(images, rows, cols)
    out_paths = {}
    if not use_cond_only:
        radiance_path = os.path.join(output_dir, f"validation_fibonacci_scene_{int(num_views):02d}_{int(epoch):05d}.exr")
        save_exr(radiance_path, grid)
        out_paths["radiance"] = radiance_path

    if images_pw:
        grid_pw = _make_image_grid(images_pw, rows, cols)
        pw_path = os.path.join(output_dir, f"validation_fibonacci_pw_given_x_{int(num_views):02d}_{int(epoch):05d}.exr")
        save_exr(pw_path, grid_pw)
        out_paths["p_w_given_x"] = pw_path
        if save_channel_exrs:
            for ch, suffix in enumerate(("r", "g", "b")):
                pw_ch = np.repeat(grid_pw[..., ch:ch + 1], 3, axis=2)
                pw_ch_path = os.path.join(
                    output_dir,
                    f"validation_fibonacci_pw_given_x_{suffix}_{int(num_views):02d}_{int(epoch):05d}.exr",
                )
                save_exr(pw_ch_path, pw_ch)

        if images_pw_points:
            grid_pw_points = _make_image_grid(images_pw_points, rows, cols)
            pw_points_path = os.path.join(
                output_dir,
                f"validation_fibonacci_pw_given_x_points_{int(num_views):02d}_{int(epoch):05d}.exr",
            )
            save_exr(pw_points_path, grid_pw_points)
            out_paths["p_w_given_x_points"] = pw_points_path

    if images_phem:
        grid_phem = _make_image_grid(images_phem, rows, cols)
        phem_path = os.path.join(
            output_dir,
            f"validation_fibonacci_p_hem_given_x_{int(num_views):02d}_{int(epoch):05d}.exr",
        )
        save_exr(phem_path, grid_phem)
        out_paths["p_hem_given_x"] = phem_path
        if save_channel_exrs:
            for ch, suffix in enumerate(("r", "g", "b")):
                phem_ch = np.repeat(grid_phem[..., ch:ch + 1], 3, axis=2)
                phem_ch_path = os.path.join(
                    output_dir,
                    f"validation_fibonacci_p_hem_given_x_{suffix}_{int(num_views):02d}_{int(epoch):05d}.exr",
                )
                save_exr(phem_ch_path, phem_ch)

    grid_cos = None
    if images_cos:
        grid_cos = _make_image_grid(images_cos, rows, cols)
        # No per-channel output for point visualization.

    if save_cos_map and grid_cos is not None:
        cos_path = os.path.join(
            output_dir,
            f"validation_fibonacci_inv_cosine_{int(num_views):02d}_{int(epoch):05d}.exr",
        )
        save_exr(cos_path, grid_cos.astype(np.float32, copy=False))
        out_paths["inv_cosine"] = cos_path

    if images_pw and px_grid_in is not None:
        px_grid = px_grid_in
        if px_grid.shape[:2] == (int(height), int(width)):
            px_grid = np.tile(px_grid, (rows, cols, 1))
        if px_grid.shape[:2] != grid_pw.shape[:2]:
            raise RuntimeError(
                f"p(x) EXR shape {px_grid.shape} does not match validation grid {grid_pw.shape}."
            )
        px_rgb = px_grid
        if px_rgb.shape[-1] == 1:
            px_rgb = np.repeat(px_rgb, 3, axis=2)
        if px_rgb.shape[-1] > 3:
            px_rgb = px_rgb[..., :3]
        lint = np.asarray(L_int, dtype=np.float32).reshape(1, 1, 3)
        if grid_cos is not None:
            radiance_px = grid_pw * px_rgb * lint * grid_cos
        else:
            radiance_px = grid_pw * px_rgb * lint
        rad_path = os.path.join(
            output_dir,
            f"validation_fibonacci_radiance_px_{int(num_views):02d}_{int(epoch):05d}.exr",
        )
        save_exr(rad_path, radiance_px)
        out_paths["radiance_px"] = rad_path

    if dir_maps_omega:
        grid_dirs_omega = _make_image_grid(dir_maps_omega, rows, cols)
        dir_omega_path = os.path.join(
            output_dir,
            f"validation_fibonacci_pomega_dir_maps_{int(num_views):02d}_{int(epoch):05d}.exr",
        )
        save_exr(dir_omega_path, grid_dirs_omega)
        out_paths["p_omega_dir_maps"] = dir_omega_path
        if save_channel_exrs:
            for ch, suffix in enumerate(("r", "g", "b")):
                dir_omega_ch = np.repeat(grid_dirs_omega[..., ch:ch + 1], 3, axis=2)
                dir_omega_ch_path = os.path.join(
                    output_dir,
                    f"validation_fibonacci_pomega_dir_maps_{suffix}_{int(num_views):02d}_{int(epoch):05d}.exr",
                )
                save_exr(dir_omega_ch_path, dir_omega_ch)

    if dir_maps_w:
        grid_dirs_w = _make_image_grid(dir_maps_w, rows, cols)
        dir_path = os.path.join(
            output_dir,
            f"validation_fibonacci_pw_dir_maps_{int(num_views):02d}_{int(epoch):05d}.exr",
        )
        save_exr(dir_path, grid_dirs_w)
        out_paths["p_w_dir_maps"] = dir_path
        if save_channel_exrs:
            for ch, suffix in enumerate(("r", "g", "b")):
                dir_ch = np.repeat(grid_dirs_w[..., ch:ch + 1], 3, axis=2)
                dir_ch_path = os.path.join(
                    output_dir,
                    f"validation_fibonacci_pw_dir_maps_{suffix}_{int(num_views):02d}_{int(epoch):05d}.exr",
                )
                save_exr(dir_ch_path, dir_ch)

    return out_paths


def _load_L_int_from_yaml_file(path: str):
    import yaml
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except Exception:
        return None
    if not isinstance(cfg, dict):
        return None
    data = cfg.get("data") if isinstance(cfg.get("data"), dict) else {}
    lint = data.get("L_int") if isinstance(data, dict) else None
    if lint is None:
        return None
    if isinstance(lint, (list, tuple)) and len(lint) == 3:
        try:
            return [float(v) for v in lint]
        except Exception:
            return None
    if isinstance(lint, str):
        vals = []
        for s in lint.replace(",", " ").split():
            try:
                vals.append(float(s))
            except ValueError:
                break
            if len(vals) == 3:
                return vals
        return None
    return None


def _load_px_exr(path: str) -> np.ndarray:
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"p(x) EXR not found: {path}")
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"OpenCV failed to read EXR: {path}")
    log_print(f"[Validation] Loaded p(x) EXR {path} with shape {img.shape} and dtype {img.dtype}")
    if img.ndim == 2:
        img = img[:, :, None]
    elif img.ndim == 3 and img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
        img = np.transpose(img, (1, 2, 0))
    if img.shape[-1] >= 3:
        img = img[:, :, :3][:, :, ::-1]
    else:
        img = np.repeat(img, 3, axis=2)
    img = np.flipud(img)
    log_print(f"[Validation] Normalized p(x) EXR to shape {img.shape}")
    return img.astype(np.float32, copy=False)


def _try_load_L_int_from_resume_artifacts(cfg_path: str):
    """
    If resuming from an experiment config inside `experiments/<run>/config.yaml`,
    try to load `data.L_int` from per-model configs in that same folder.
    """
    cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
    candidates = [
        os.path.join(cfg_dir, "config_model_unconditional.yaml"),
        os.path.join(cfg_dir, "config_model_conditional.yaml"),
    ]
    for cand in candidates:
        vals = _load_L_int_from_yaml_file(cand)
        if vals is not None:
            return vals, cand
    vals = _load_L_int_from_yaml_file(cfg_path)
    if vals is not None:
        return vals, cfg_path
    return None, None


def parse_args():
    args = parse_yaml_args()
    
    # For multi-model configs, we need to extract model params from the first model
    # to satisfy required args validation
    if hasattr(args, 'cfg_path') and args.cfg_path:
        cfg = load_yaml(args.cfg_path)
        if 'models' in cfg and isinstance(cfg['models'], dict):
            # Multi-model config: use first model's config for required args
            first_model_name = list(cfg['models'].keys())[0]
            first_model_cfg = cfg['models'][first_model_name]
            for key, value in first_model_cfg.items():
                if not hasattr(args, key):
                    setattr(args, key, value)

    # Backward/forward compatible scheduler naming (must happen before required-args check).
    if not hasattr(args, "lr_schedule") and hasattr(args, "lr_scheduler"):
        setattr(args, "lr_schedule", getattr(args, "lr_scheduler"))
    if not hasattr(args, "lr_scheduler") and hasattr(args, "lr_schedule"):
        setattr(args, "lr_scheduler", getattr(args, "lr_schedule"))
    if not hasattr(args, "lr_schedule"):
        setattr(args, "lr_schedule", "none")
    if not hasattr(args, "lr_scheduler"):
        setattr(args, "lr_scheduler", getattr(args, "lr_schedule"))
    
    # Make sure we have the minimal required args
    required_args = RequiredArgs.train
    
    missing_args = [arg for arg in required_args if not hasattr(args, arg)]
    if len(missing_args) > 0:
        raise ValueError(f"Missing required config arguments: {missing_args}")
    
    # Validate that we're in online mode
    if hasattr(args, 'data_mode') and args.data_mode != "online":
        raise ValueError("This script only supports online training (data_mode='online')")
    
    if not hasattr(args, 'xml_file') or not args.xml_file:
        raise ValueError("--xml_file is required for online training")

    # Distill-style stability knobs (safe defaults when absent in YAML).
    if not hasattr(args, "prodigy_lr"):
        setattr(args, "prodigy_lr", 1.0)
    if not hasattr(args, "lr_warmup_steps"):
        setattr(args, "lr_warmup_steps", 0)
    if not hasattr(args, "min_lr_ratio"):
        setattr(args, "min_lr_ratio", 0.1)
    if not hasattr(args, "ema_decay"):
        setattr(args, "ema_decay", 0.0)
    if not hasattr(args, "ema_for_validation"):
        setattr(args, "ema_for_validation", True)
    if not hasattr(args, "ema_for_checkpoint"):
        setattr(args, "ema_for_checkpoint", True)
    if not hasattr(args, "hemisphere_tcnn_config"):
        setattr(args, "hemisphere_tcnn_config", "")
    if not hasattr(args, "dir_frame_mode"):
        if hasattr(args, "direction_frame_mode"):
            setattr(args, "dir_frame_mode", getattr(args, "direction_frame_mode"))
        else:
            # For luminaire-surface directional learning, mesh-normal frame is the default.
            setattr(args, "dir_frame_mode", "mesh_normal")
    
    return args


def _set_drjit_cuda_device(device_index: int) -> tuple[int | None, int | None, int | None]:
    """Set Dr.Jit's per-thread CUDA device when the Python binding does not expose it."""
    import ctypes
    import drjit as dr

    drjit_dir = Path(dr.__file__).resolve().parent
    library_names = ["libdrjit-core.so", "drjit-core.dll", "libdrjit-core.dylib"]
    if os.name == "nt":
        library_names = ["drjit-core.dll", "libdrjit-core.so", "libdrjit-core.dylib"]
    elif sys.platform == "darwin":
        library_names = ["libdrjit-core.dylib", "libdrjit-core.so", "drjit-core.dll"]

    lib = None
    load_errors = []
    for library_name in library_names:
        lib_path = drjit_dir / library_name
        if not lib_path.exists():
            continue
        try:
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                with os.add_dll_directory(str(drjit_dir)):
                    lib = ctypes.CDLL(str(lib_path))
            else:
                lib = ctypes.CDLL(str(lib_path))
            break
        except OSError as exc:
            load_errors.append(f"{lib_path}: {exc}")
    if lib is None:
        details = "; ".join(load_errors) if load_errors else f"searched {', '.join(library_names)} in {drjit_dir}"
        raise RuntimeError(f"Could not load Dr.Jit core library ({details}).")

    def required_symbol(names: tuple[str, ...]):
        for name in names:
            try:
                return getattr(lib, name)
            except AttributeError:
                continue
        raise RuntimeError(f"Dr.Jit core library is missing required symbol(s): {', '.join(names)}")

    count_fn = required_symbol(("_Z21jit_cuda_device_countv", "?jit_cuda_device_count@@YAHXZ"))
    count_fn.restype = ctypes.c_int
    set_fn = required_symbol(("_Z19jit_cuda_set_devicei", "?jit_cuda_set_device@@YAXH@Z"))
    set_fn.argtypes = [ctypes.c_int]
    set_fn.restype = None
    current_fn = required_symbol(("_Z15jit_cuda_devicev", "?jit_cuda_device@@YAHXZ"))
    current_fn.restype = ctypes.c_int
    raw_fn = required_symbol(("_Z19jit_cuda_device_rawv", "?jit_cuda_device_raw@@YAHXZ"))
    raw_fn.restype = ctypes.c_int

    device_count = int(count_fn())
    if not (0 <= int(device_index) < device_count):
        raise RuntimeError(
            f"Dr.Jit CUDA device index {device_index} is out of range for "
            f"{device_count} Dr.Jit-compatible device(s)."
        )
    set_fn(int(device_index))
    return device_count, int(current_fn()), int(raw_fn())


def _configure_rank_device_and_mitsuba(args, accelerator: Accelerator) -> tuple[torch.device, bool, int]:
    """Bind this process to its local CUDA device before initializing Mitsuba CUDA state."""
    use_gpu = torch.cuda.is_available() and bool(getattr(args, "use_gpu_for_online_datagen", True))
    original_local_rank = int(
        os.environ.get("FLOWMATCHING_ORIGINAL_LOCAL_RANK", getattr(accelerator, "local_process_index", 0))
    )
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    original_visible_devices = os.environ.get("FLOWMATCHING_ORIGINAL_CUDA_VISIBLE_DEVICES", visible_devices)
    cuda_isolated = os.environ.get("FLOWMATCHING_RANK_CUDA_ISOLATED") == "1"
    local_device_index = 0 if cuda_isolated else original_local_rank
    device = accelerator.device
    drjit_device_count = None
    drjit_device = None
    drjit_raw_device = None

    if use_gpu:
        if "cuda_ad_rgb" not in mi.variants():
            raise RuntimeError("Mitsuba cuda_ad_rgb variant is unavailable, but GPU online datagen was requested.")
        device_count = int(torch.cuda.device_count())
        if device_count <= 0:
            raise RuntimeError("Torch reports CUDA is available, but no CUDA devices are visible.")
        if local_device_index >= device_count:
            raise RuntimeError(
                f"Local CUDA device index {local_device_index} cannot be used; "
                f"only {device_count} visible device(s)."
            )
        torch.cuda.set_device(local_device_index)
        if device.type != "cuda":
            raise RuntimeError(f"Accelerate selected non-CUDA device {device} while GPU datagen is enabled.")
        if device.index is not None and int(device.index) != local_device_index:
            raise RuntimeError(
                f"Accelerate selected {device}, but this rank maps to cuda:{local_device_index}. "
                "Check the Accelerate launch configuration."
            )
        mi.set_variant("cuda_ad_rgb")
        drjit_device_count, drjit_device, drjit_raw_device = _set_drjit_cuda_device(local_device_index)
        device = torch.device(f"cuda:{local_device_index}")
    else:
        mi.set_variant("llvm_ad_rgb")

    base_seed = int(getattr(args, "seed", 0))
    rank_seed = base_seed + int(accelerator.process_index) * 100003
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    if use_gpu:
        current_device = torch.cuda.current_device()
        current_name = torch.cuda.get_device_name(current_device)
    else:
        current_device = "cpu"
        current_name = "CPU"
    print(
        "[RankDevice] "
        f"rank={accelerator.process_index}, local_rank={original_local_rank}, "
        f"accelerate_local_rank={accelerator.local_process_index}, "
        f"cuda_isolated={cuda_isolated}, visible_cuda={visible_devices!r}, "
        f"original_visible_cuda={original_visible_devices!r}, "
        f"torch_current_device={current_device} ({current_name}), "
        f"training_device={device}, mitsuba_variant={mi.variant()}, "
        f"drjit_device={drjit_device}/{drjit_device_count}, drjit_raw_device={drjit_raw_device}, "
        f"seed={rank_seed}",
        flush=True,
    )
    return device, use_gpu, rank_seed


def main():
    global log_file_handle
    args = parse_args()
    
    # Check if multi-model training is enabled
    is_multi_model = is_multi_model_config(args.cfg_path)
    
    mixed_precision = args.mixed_precision if torch.cuda.is_available() else "no"
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=mixed_precision,
        log_with="tensorboard" if args.tensorboard else None,
        project_dir=args.experiments_dir if args.tensorboard else None,
    )
    device, use_gpu, rank_seed = _configure_rank_device_and_mitsuba(args, accelerator)
    world_size = max(1, int(accelerator.num_processes))
    
    # Print multi-GPU information
    if _is_primary_process(accelerator):
        print(f"Distributed training: {accelerator.distributed_type}")
        print(f"Number of processes: {accelerator.num_processes}")
        print(f"Process index: {accelerator.process_index}")
        print(f"Local process index: {accelerator.local_process_index}")
        print(f"Original local process index: {os.environ.get('FLOWMATCHING_ORIGINAL_LOCAL_RANK', accelerator.local_process_index)}")
        print(f"CUDA_VISIBLE_DEVICES for this process: {os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
        print(f"Device: {device}")
        print(f"Rank seed: {rank_seed}")
        if torch.cuda.is_available():
            print(f"Total GPUs available: {torch.cuda.device_count()}")
        if is_multi_model:
            print("Multi-model training: ENABLED")
    
    # Create timestamp for this training run
    timestamp = torch.zeros(1, device=device)
    if _is_primary_process(accelerator):
        timestamp += datetime.now().timestamp()
    timestamp = broadcast(timestamp)
    timestamp_str = datetime.fromtimestamp(timestamp.item()).strftime("%Y%m%d_%H%M%S")
    
    # Create experiment directory structure
    experiment_base_dir = f"{args.experiments_dir}/{timestamp_str}"
    checkpoint_dir = f"{experiment_base_dir}/ckpts"
    
    # Update log file path with timestamp if specified
    if args.log_file:
        log_file_path = Path(args.log_file)
        args.log_file = f"{experiment_base_dir}/{log_file_path.name}"
    
    # Setup TensorBoard directory with timestamp
    tensorboard_dir = f"{experiment_base_dir}/tensorboard" if args.tensorboard else None
    
    if args.channel_conditioning:
        log_print("Using channel conditioning (one-hot encoding for channel mask)", accelerator)
    
    # Setup logging
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file_handle = open(log_path, 'w', encoding='utf-8')
        log_print(f"Logging to file: {log_path}", accelerator)
    else:
        log_print("Logging to stdout only", accelerator)
    
    log_print(f"Training session: {timestamp_str}", accelerator)
    log_print(f"Checkpoints will be saved to: {checkpoint_dir}", accelerator)
    
    # Load original config for saving and multi-model handling
    import yaml
    original_cfg = load_yaml(args.cfg_path)
    
    # Save config
    if _is_primary_process(accelerator):
        try:
            used_cfg = None
            cfg_save_path = Path(experiment_base_dir) / 'config.yaml'
            if hasattr(args, '_config_dict'):
                used_cfg = args._config_dict
            elif hasattr(args, 'cfg_path') and args.cfg_path:
                used_cfg = original_cfg
            
            if used_cfg is not None:
                cfg_save_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cfg_save_path, 'w') as f:
                    yaml.dump(used_cfg, f, default_flow_style=False, sort_keys=False)
                log_print(f"Saved config to: {cfg_save_path}", accelerator)
        except Exception as e:
            log_print(f"Warning: failed to save used config: {e}", accelerator)
    
    # Setup TensorBoard
    writer = None
    if args.tensorboard:
        writer = SummaryWriter(log_dir=tensorboard_dir)
        log_print(f"TensorBoard logs will be saved to: {tensorboard_dir}", accelerator)
        log_print(f"Start TensorBoard with: tensorboard --logdir {tensorboard_dir}", accelerator)
    
    # Log all arguments
    log_print("Training arguments:", accelerator)
    for arg, value in vars(args).items():
        log_print(f"  --{arg}: {value}", accelerator)
    log_print("", accelerator)

    validation_cos_saved = False
    px_grid_cache = None

    validation_views = int(getattr(args, "validation_fibonacci_views", 0) or 0)
    if validation_views > 0:
        validation_every = int(getattr(args, "validation_every", getattr(args, "save_freq", 1)) or 1)
        val_height = int(getattr(args, "validation_height", 256))
        val_width = int(getattr(args, "validation_width", 256))
        val_ortho_scale = float(getattr(args, "validation_ortho_scale", 1.05))
        val_camera_radius = getattr(args, "validation_camera_radius", None)
        val_camera_model = _resolve_validation_camera_model(getattr(args, "validation_camera_model", "orthographic"))
        val_fov = float(getattr(args, "validation_fov", 60.0))
        val_px_camera_model = _resolve_validation_camera_model(getattr(args, "validation_px_camera_model", "orthographic"))
        val_ray_tile_size = int(getattr(args, "validation_ray_tile_size", 65536))
        val_eval_tile_size = int(getattr(args, "validation_eval_tile_size", 2**18))
        val_mask_with_scene = bool(getattr(args, "validation_mask_with_scene_intersect", True))
        val_use_epoch_seed = bool(getattr(args, "validation_use_epoch_seed", False))
        log_print(
            "[Validation] Enabled fibonacci renders: "
            f"views={validation_views}, every={validation_every} epochs, "
            f"res={val_width}x{val_height}, camera_model={val_camera_model}, "
            f"ortho_scale={val_ortho_scale}, fov={val_fov}, px_camera_model={val_px_camera_model}, "
            f"camera_radius={val_camera_radius}, ray_tile_size={val_ray_tile_size}, "
            f"eval_tile_size={val_eval_tile_size}, mask_with_scene_intersect={val_mask_with_scene}, "
            f"use_epoch_seed={val_use_epoch_seed}",
            accelerator,
        )
    
    try:
        # Load Mitsuba scene
        log_print(f"Loading scene from: {args.xml_file}", accelerator)
        scene = mi.load_file(args.xml_file)
        bbox = scene.bbox()
        bbox_min_np = np.array(bbox.min, dtype=np.float32)
        bbox_max_np = np.array(bbox.max, dtype=np.float32)
        
        sphere_center_base, sphere_radius_base = bounding_sphere_from_vertices(args.xml_file)

        if hasattr(args, 'sphere_center') and args.sphere_center:
            sphere_center_base = np.array(args.sphere_center, dtype=np.float32)

        if hasattr(args, 'sphere_radius') and args.sphere_radius:
            sphere_radius = float(args.sphere_radius)
            multiplier = 1.0
        else:
            multiplier = SPHERE_RADIUS_SHELL_MULTIPLIER
            if hasattr(args, 'sphere_radius_multiplier'):
                multiplier = args.sphere_radius_multiplier
            sphere_radius = sphere_radius_base * multiplier

        sphere_center_np = sphere_center_base
        log_print(f"Shifted sphere center: {sphere_center_np}, base center: {sphere_center_base}")
        log_print(f"Computed sphere radius: {sphere_radius:.3f} (base: {sphere_radius_base:.3f}, multiplier: {multiplier})")

        shell_bbox_min_np, shell_bbox_max_np = _sphere_bbox_from_params(
            sphere_center_np,
            sphere_radius,
        )

        # Convert to torch tensors
        sphere_center = torch.from_numpy(sphere_center_np)
        bbox_min = torch.from_numpy(bbox_min_np)
        bbox_max = torch.from_numpy(bbox_max_np)
        shell_bbox_min = torch.from_numpy(shell_bbox_min_np)
        shell_bbox_max = torch.from_numpy(shell_bbox_max_np)
        # Apply bbox scaling for normalization
        bbox_multiplier = args.bbox_multiplier if hasattr(args, 'bbox_multiplier') else 10.0
        bbox_center = (bbox_min + bbox_max) / 2.0
        bbox_size = bbox_max - bbox_min
        bbox_min_scaled = bbox_center - bbox_size * bbox_multiplier / 2.0
        bbox_max_scaled = bbox_center + bbox_size * bbox_multiplier / 2.0
        
        log_print(f"Scene bbox: min={bbox_min_np}, max={bbox_max_np}", accelerator)
        log_print(f"Sphere: center={sphere_center_np}, radius={sphere_radius:.3f}", accelerator)
        log_print(f"Shell bbox: min={shell_bbox_min_np}, max={shell_bbox_max_np}", accelerator)
        log_print(f"Normalized bbox: min={bbox_min_scaled.numpy()}, max={bbox_max_scaled.numpy()}", accelerator)
        
        # Create per-GPU buffer
        coords_pos = args.coords_pos if hasattr(args, 'coords_pos') else "spherical"
        coords_dir = args.coords_dir if hasattr(args, 'coords_dir') else "spherical"
        dual_disk_mode = str(coords_dir).lower() == "dual_disk_orthographic"
        buffer_capacity = args.online_capacity if hasattr(args, 'online_capacity') else 100000
        online_max_depth = int(getattr(args, "online_max_depth", -1))
        online_sample_scheme = resolve_online_sample_scheme(getattr(args, "online_sample_scheme", None))
        use_thp_weighted = online_sample_scheme == "thp_weighted"
        configured_online_rr_depth = int(getattr(args, "online_rr_depth", 5))
        online_rr_depth = configured_online_rr_depth if use_thp_weighted else 1
        dir_world_space = bool(getattr(args, "dir_world_space", False))
        dir_frame_mode = resolve_dir_frame_mode(
            getattr(args, "dir_frame_mode", getattr(args, "direction_frame_mode", None)),
            default="mesh_normal",
        )
        apply_cosine_correction = bool(dir_world_space) and (not dual_disk_mode)
        log_print(f"Direction vectors in world space: {dir_world_space}", accelerator)
        log_print(f"Direction local frame mode: {dir_frame_mode}", accelerator)
        if dual_disk_mode:
            log_print("Directional mode: dual_disk_orthographic (p(hem) * p(disk|hem,x))", accelerator)
        
        log_print(f"Creating GPU buffer with capacity {buffer_capacity}", accelerator)
        log_print(f"Coordinate systems: pos={coords_pos}, dir={coords_dir}", accelerator)
        log_print(f"[OnlineSampling] scheme={online_sample_scheme}", accelerator)
        log_print(f"Online light tracing max depth: {online_max_depth}", accelerator)
        if use_thp_weighted:
            log_print(f"Online light tracing rr_depth: {online_rr_depth}", accelerator)
        else:
            log_print(
                "Online light tracing rr_depth: 1 "
                f"(online_rr_depth={configured_online_rr_depth} ignored for scheme={online_sample_scheme})",
                accelerator,
            )
        
        gpu_buffer = SimpleGPUBuffer(
            scene=scene,
            capacity=buffer_capacity,
            device=device,
            sphere_center=sphere_center,
            sphere_radius=sphere_radius,
            bbox_min=bbox_min_scaled,
            bbox_max=bbox_max_scaled,
            bbox_min_lum=shell_bbox_min,
            bbox_max_lum=shell_bbox_max,
            coords_pos=coords_pos,
            coords_dir=coords_dir,
            dir_world_space=dir_world_space,
            dir_frame_mode=dir_frame_mode,
            max_depth=online_max_depth,
            rr_depth=online_rr_depth,
            online_sample_scheme=online_sample_scheme,
            log_refill_progress=bool(getattr(args, "online_log_refill_progress", False)),
            log_prefix=(
                f"[GPUBuffer rank={accelerator.process_index} "
                f"local={os.environ.get('FLOWMATCHING_ORIGINAL_LOCAL_RANK', accelerator.local_process_index)} "
                f"visible={os.environ.get('CUDA_VISIBLE_DEVICES', '')}]"
            ),
        )

        
        # Model setup - support both single and multi-model configurations
        models_dict = load_models_from_config(args.cfg_path)
        model_names = list(models_dict.keys())
        num_models = len(model_names)
        
        if is_multi_model:
            log_print(f"Training {num_models} models simultaneously: {model_names}", accelerator)
        
        # Create data structures for each model
        models = {}
        optimizers = {}
        schedulers = {}
        model_lrs = {}
        hemisphere_nets = {}
        hemisphere_optimizers = {}
        hemisphere_schedulers = {}
        hemisphere_lrs = {}
        checkpoint_dirs = {}
        config_paths = {}
        training_modes = {}  # Per-model training modes
        model_channel_conditioning = {}  # Per-model channel conditioning flags
        model_hemisphere_conditioning = {}  # Per-model hemisphere conditioning flags
        model_condition_dims = {}  # Per-model condition dimensions
        model_hemisphere_base_dims = {}  # Per-model p(hem) base conditioning dimensions
        
        dataset_name = os.path.splitext(os.path.basename(args.xml_file))[0]
        
        for model_name in model_names:
            model_instance, model_cfg = models_dict[model_name]
            model_instance = model_instance.to(device)
            models[model_name] = model_instance
            
            # Determine training mode for this model
            samples_dim = model_cfg.get('samples_dim', 2)
            condition_dim = model_cfg.get('condition_dim', 0)
            training_mode = get_training_mode(samples_dim, condition_dim)
            training_modes[model_name] = training_mode
            model_condition_dims[model_name] = condition_dim
            
            # Store channel conditioning flag for this model
            model_channel_conditioning[model_name] = model_cfg.get('channel_conditioning', False)
            model_hemisphere_conditioning[model_name] = bool(model_cfg.get('hemisphere_conditioning', False))
            model_hemisphere_base_dims[model_name] = None
            if (not dual_disk_mode) and model_hemisphere_conditioning[model_name]:
                raise RuntimeError(
                    f"[{model_name}] hemisphere_conditioning=true is only supported with coords_dir=dual_disk_orthographic."
                )
            
            log_print(f"\n[{model_name}] Model: {model_instance}", accelerator)
            log_print(f"[{model_name}] Training mode: {training_mode}", accelerator)
            log_print(f"[{model_name}] Using activation: {model_cfg.get('activation', 'unknown')}", accelerator)
            
            if _is_primary_process(accelerator):
                total_params = sum(p.numel() for p in model_instance.parameters())
                trainable_params = sum(p.numel() for p in model_instance.parameters() if p.requires_grad)
                log_print(f"[{model_name}] Total parameters: {total_params:,}", accelerator)
                log_print(f"[{model_name}] Trainable parameters: {trainable_params:,}", accelerator)
            
            # Create optimizer for this model
            optimizer, lr = create_optimizer(model_instance, args)
            optimizers[model_name] = optimizer
            model_lrs[model_name] = lr
            log_print(f"[{model_name}] Using optimizer: {optimizer.__class__.__name__} with lr={lr}", accelerator)
            
            # Create scheduler for this model
            scheduler = create_scheduler(optimizer, args)
            schedulers[model_name] = scheduler

            # Optional hemisphere classifier for dual-disk directional conditioning.
            hemisphere_nets[model_name] = None
            hemisphere_optimizers[model_name] = None
            hemisphere_schedulers[model_name] = None
            hemisphere_lrs[model_name] = 0.0
            if dual_disk_mode:
                if not model_channel_conditioning[model_name]:
                    raise RuntimeError(
                        f"[{model_name}] dual_disk_orthographic requires channel_conditioning=true."
                    )
                if not model_hemisphere_conditioning[model_name]:
                    raise RuntimeError(
                        f"[{model_name}] dual_disk_orthographic requires hemisphere_conditioning=true."
                    )
                hem_cfg_path = (
                    model_cfg.get("hemisphere_tcnn_config")
                    or getattr(args, "hemisphere_tcnn_config", "")
                )
                if not hem_cfg_path:
                    raise RuntimeError(
                        f"[{model_name}] Missing hemisphere_tcnn_config for dual_disk_orthographic."
                    )
                hem_cfg_path = _resolve_cfg_relative_path(str(hem_cfg_path), getattr(args, "cfg_path", None))
                if not os.path.exists(hem_cfg_path):
                    raise FileNotFoundError(
                        f"[{model_name}] Hemisphere TCNN config not found: '{hem_cfg_path}'. "
                        "Tried resolving relative to CWD, cfg directory, repo root, and repo_root/configs."
                    )
                tcnn_cfg = load_tcnn_config(hem_cfg_path)
                base_dim = _resolve_hemisphere_base_dim(condition_dim, tcnn_cfg)
                model_hemisphere_base_dims[model_name] = base_dim
                hem_net = TorchDistillTCNNChannelOneHot(
                    tcnn_config=tcnn_cfg,
                    base_input_dim=base_dim,
                    num_classes=3,
                    output_dim=1,
                ).to(device)
                hem_opt, hem_lr = create_optimizer(hem_net, args)
                hem_sched = create_scheduler(hem_opt, args)
                hemisphere_nets[model_name] = hem_net
                hemisphere_optimizers[model_name] = hem_opt
                hemisphere_schedulers[model_name] = hem_sched
                hemisphere_lrs[model_name] = hem_lr
                log_print(
                    f"[{model_name}] Using hemisphere TCNN: cfg={hem_cfg_path}, base_dim={base_dim}, lr={hem_lr}",
                    accelerator,
                )
                if _is_primary_process(accelerator):
                    hem_total = sum(p.numel() for p in hem_net.parameters())
                    hem_train = sum(p.numel() for p in hem_net.parameters() if p.requires_grad)
                    log_print(f"[{model_name}] Hemisphere params: total={hem_total:,}, trainable={hem_train:,}", accelerator)
            
            # Create checkpoint directory for this model
            if is_multi_model:
                model_ckpt_dir = f"{checkpoint_dir}/{model_name}"
                model_cfg_path = Path(experiment_base_dir) / f'config_{model_name}.yaml'
            else:
                model_ckpt_dir = checkpoint_dir
                model_cfg_path = Path(experiment_base_dir) / 'config.yaml'
            
            checkpoint_dirs[model_name] = model_ckpt_dir
            config_paths[model_name] = model_cfg_path
            os.makedirs(model_ckpt_dir, exist_ok=True)
            
            # For multi-model, create individual config files
            if is_multi_model and _is_primary_process(accelerator):
                create_model_config_yaml(original_cfg, model_name, model_cfg, model_cfg_path)
                log_print(f"[{model_name}] Saved config to: {model_cfg_path}", accelerator)
        
        # Use a unified prefix for all models based on dataset
        prefix = f"{dataset_name}_flowmatching_simple"
        scheduler_cfg = _create_scheduler_config(args, world_size=world_size)
        ema_decay_base = float(getattr(args, "ema_decay", 0.0))
        ema_decay = _scale_ema_decay_by_world_size(ema_decay_base, world_size)
        use_ema_for_validation = bool(getattr(args, "ema_for_validation", True))
        use_ema_for_checkpoint = bool(getattr(args, "ema_for_checkpoint", True))
        log_print(
            "[Stability] "
            f"lr_schedule={scheduler_cfg['mode']}, warmup_steps={scheduler_cfg['warmup_steps']} "
            f"(base={scheduler_cfg['warmup_steps_base']}, world_size={scheduler_cfg['world_size']}), "
            f"min_lr_ratio={scheduler_cfg['min_lr_ratio']}, grad_clip_norm={getattr(args, 'grad_clip_norm', 0.0)}, "
            f"ema_decay={ema_decay:.8f} (base={ema_decay_base:.8f}), "
            f"prodigy_lr={getattr(args, 'prodigy_lr', 1.0)}",
            accelerator,
        )
        
        criterion = torch.nn.MSELoss(reduction='none')
        log_print(f"\nUsing loss function: {criterion.__class__.__name__}", accelerator)
        
        # Prepare all models and optimizers with Accelerate
        for model_name in model_names:
            if schedulers[model_name] is not None:
                models[model_name], optimizers[model_name], schedulers[model_name] = accelerator.prepare(
                    models[model_name], optimizers[model_name], schedulers[model_name]
                )
            else:
                models[model_name], optimizers[model_name] = accelerator.prepare(
                    models[model_name], optimizers[model_name]
                )
            if hemisphere_nets[model_name] is not None:
                if hemisphere_schedulers[model_name] is not None:
                    hemisphere_nets[model_name], hemisphere_optimizers[model_name], hemisphere_schedulers[model_name] = accelerator.prepare(
                        hemisphere_nets[model_name], hemisphere_optimizers[model_name], hemisphere_schedulers[model_name]
                    )
                else:
                    hemisphere_nets[model_name], hemisphere_optimizers[model_name] = accelerator.prepare(
                        hemisphere_nets[model_name], hemisphere_optimizers[model_name]
                    )
        
        # Resume from checkpoint if specified
        start_epoch = 1
        if hasattr(args, 'resume_from_ckpt') and args.resume_from_ckpt:
            # Resolve using the same fallback strategy used for other config-relative assets.
            def resolve_ckpt_path(ckpt_path):
                resolved = _resolve_cfg_relative_path(str(ckpt_path), getattr(args, "cfg_path", None))
                if not os.path.exists(resolved):
                    raise FileNotFoundError(
                        f"Checkpoint not found: '{resolved}' (from resume_from_ckpt='{ckpt_path}')."
                    )
                return resolved
            
            if is_multi_model:
                # Multi-model checkpoint loading: expects a list of checkpoint paths
                ckpt_paths = args.resume_from_ckpt
                if not isinstance(ckpt_paths, list):
                    raise ValueError(f"For multi-model training, resume_from_ckpt must be a list of checkpoint paths. "
                                   f"Got {type(ckpt_paths).__name__} instead.")
                
                if len(ckpt_paths) != num_models:
                    raise ValueError(f"Number of checkpoint paths ({len(ckpt_paths)}) must match "
                                   f"number of models ({num_models}). Models: {model_names}")
                
                # Resolve all checkpoint paths
                ckpt_paths = [resolve_ckpt_path(p) for p in ckpt_paths]
                
                # Load each checkpoint and track epochs
                checkpoint_epochs = []
                for idx, (model_name, ckpt_path) in enumerate(zip(model_names, ckpt_paths)):
                    log_print(f"[{model_name}] Loading checkpoint from: {ckpt_path}", accelerator)
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                    state_dict = migrate_old_checkpoint(checkpoint['model_state_dict'])
                    # Use unwrap_model to handle DDP wrapper from accelerator.prepare()
                    accelerator.unwrap_model(models[model_name]).load_state_dict(state_dict)
                    if hemisphere_nets[model_name] is not None:
                        hem_state = checkpoint.get("hemisphere_state_dict", None)
                        if hem_state is not None:
                            accelerator.unwrap_model(hemisphere_nets[model_name]).load_state_dict(hem_state)
                        elif dual_disk_mode:
                            raise RuntimeError(
                                f"[{model_name}] Checkpoint missing hemisphere_state_dict in dual-disk mode."
                            )
                    
                    ckpt_epoch = checkpoint.get('epoch', 0)
                    checkpoint_epochs.append(ckpt_epoch)
                    log_print(f"[{model_name}] Checkpoint epoch: {ckpt_epoch}", accelerator)
                    
                    if not args.load_only_model_weights:
                        optimizers[model_name].load_state_dict(checkpoint['optimizer_state_dict'])
                        if schedulers[model_name] is not None and 'scheduler_state_dict' in checkpoint:
                            schedulers[model_name].load_state_dict(checkpoint['scheduler_state_dict'])
                        if hemisphere_nets[model_name] is not None:
                            hem_opt_state = checkpoint.get("hemisphere_optimizer_state_dict", None)
                            if hem_opt_state is not None:
                                hemisphere_optimizers[model_name].load_state_dict(hem_opt_state)
                            hem_sched_state = checkpoint.get("hemisphere_scheduler_state_dict", None)
                            if hemisphere_schedulers[model_name] is not None and hem_sched_state is not None:
                                hemisphere_schedulers[model_name].load_state_dict(hem_sched_state)
                
                # Resume from the minimum shared epoch
                min_epoch = min(checkpoint_epochs)
                start_epoch = min_epoch + 1
                log_print(f"Checkpoint epochs: {dict(zip(model_names, checkpoint_epochs))}", accelerator)
                log_print(f"Resuming from minimum shared epoch: {start_epoch}", accelerator)
            else:
                # Single model checkpoint loading
                model_name = model_names[0]
                ckpt_path = args.resume_from_ckpt
                # Handle case where single model might receive a list with one element
                if isinstance(ckpt_path, list):
                    if len(ckpt_path) != 1:
                        raise ValueError(f"For single-model training, resume_from_ckpt should be a single path "
                                       f"or a list with exactly one path. Got {len(ckpt_path)} paths.")
                    ckpt_path = ckpt_path[0]
                
                ckpt_path = resolve_ckpt_path(ckpt_path)
                log_print(f"Loading checkpoint from: {ckpt_path}", accelerator)
                checkpoint = torch.load(ckpt_path, map_location='cpu')
                state_dict = migrate_old_checkpoint(checkpoint['model_state_dict'])
                # Use unwrap_model to handle DDP wrapper from accelerator.prepare()
                accelerator.unwrap_model(models[model_name]).load_state_dict(state_dict)
                if hemisphere_nets[model_name] is not None:
                    hem_state = checkpoint.get("hemisphere_state_dict", None)
                    if hem_state is not None:
                        accelerator.unwrap_model(hemisphere_nets[model_name]).load_state_dict(hem_state)
                    elif dual_disk_mode:
                        raise RuntimeError(
                            f"[{model_name}] Checkpoint missing hemisphere_state_dict in dual-disk mode."
                        )
                if not args.load_only_model_weights:
                    optimizers[model_name].load_state_dict(checkpoint['optimizer_state_dict'])
                    if schedulers[model_name] is not None and 'scheduler_state_dict' in checkpoint:
                        schedulers[model_name].load_state_dict(checkpoint['scheduler_state_dict'])
                    if hemisphere_nets[model_name] is not None:
                        hem_opt_state = checkpoint.get("hemisphere_optimizer_state_dict", None)
                        if hem_opt_state is not None:
                            hemisphere_optimizers[model_name].load_state_dict(hem_opt_state)
                        hem_sched_state = checkpoint.get("hemisphere_scheduler_state_dict", None)
                        if hemisphere_schedulers[model_name] is not None and hem_sched_state is not None:
                            hemisphere_schedulers[model_name].load_state_dict(hem_sched_state)
                    start_epoch = checkpoint['epoch'] + 1
                log_print(f"Resuming from epoch {start_epoch}", accelerator)

        unwrapped_models = {name: accelerator.unwrap_model(models[name]) for name in model_names}
        unwrapped_hemisphere_nets = {
            name: (accelerator.unwrap_model(hemisphere_nets[name]) if hemisphere_nets[name] is not None else None)
            for name in model_names
        }
        ema_states = {}
        if 0.0 < ema_decay < 1.0:
            for model_name in model_names:
                state = _init_ema_state(unwrapped_models[model_name], ema_decay)
                if state is not None:
                    ema_states[model_name] = state
            log_print(
                f"[EMA] Enabled with decay={ema_decay:.6f} (base={ema_decay_base:.6f}) "
                f"(validation={use_ema_for_validation}, checkpoint={use_ema_for_checkpoint})",
                accelerator,
            )
        else:
            ema_states = {}

        validation_views = int(getattr(args, "validation_fibonacci_views", 0) or 0)
        validation_run_before_training = bool(getattr(args, "validation_run_before_training", True))
        if validation_views > 0 and validation_run_before_training:
            validation_every = int(getattr(args, "validation_every", getattr(args, "save_freq", 1)) or 1)
            px_exr_path = getattr(args, "validation_px_exr", None)
            if px_grid_cache is None and px_exr_path:
                px_grid_cache = _load_px_exr(px_exr_path)
            px_grid = px_grid_cache
            accelerator.wait_for_everyone()
            # Use a consistent L_int estimate across processes.
            L_int_local = gpu_buffer.get_L_int().to(device=device, dtype=torch.float32)
            L_int_global = accelerator.reduce(L_int_local, reduction="mean")
            if torch.all(L_int_global.abs() < 1e-12):
                lint_seed = torch.zeros(3, device=device, dtype=torch.float32)
                lint_src = None
                if _is_primary_process(accelerator) and getattr(args, "cfg_path", None):
                    vals, lint_src = _try_load_L_int_from_resume_artifacts(args.cfg_path)
                    if vals is not None:
                        lint_seed[:] = torch.tensor(vals, device=device, dtype=torch.float32)
                lint_seed = broadcast(lint_seed)
                if torch.all(lint_seed.abs() > 0):
                    if _is_primary_process(accelerator):
                        log_print(f"[Validation] Using L_int from {lint_src}: {lint_seed.tolist()}", accelerator)
                    L_int_global = lint_seed
                else:
                    if _is_primary_process(accelerator):
                        log_print("[Validation] L_int not estimated yet; using L_int=[1,1,1] (PDF-like initial render).", accelerator)
                    L_int_global = torch.ones_like(L_int_global)

            if _is_primary_process(accelerator):
                val_height = int(getattr(args, "validation_height", 256))
                val_width = int(getattr(args, "validation_width", 256))
                val_ortho_scale = float(getattr(args, "validation_ortho_scale", 1.05))
                val_camera_radius = getattr(args, "validation_camera_radius", None)
                val_camera_model = _resolve_validation_camera_model(getattr(args, "validation_camera_model", "orthographic"))
                val_fov = float(getattr(args, "validation_fov", 60.0))
                val_px_camera_model = _resolve_validation_camera_model(getattr(args, "validation_px_camera_model", "orthographic"))
                val_ray_tile_size = int(getattr(args, "validation_ray_tile_size", 65536))
                val_eval_tile_size = int(getattr(args, "validation_eval_tile_size", 2**18))
                val_mask_with_scene = bool(getattr(args, "validation_mask_with_scene_intersect", True))
                val_spp = int(getattr(args, "validation_spp", 1))
                val_seed = int(getattr(args, "validation_seed", 0))
                val_use_epoch_seed = bool(getattr(args, "validation_use_epoch_seed", False))
                val_dir_maps = bool(getattr(args, "validation_dir_map", True))
                val_fixed_points = bool(getattr(args, "validation_fixed_points", True))
                val_save_channel_exrs = bool(getattr(args, "validation_save_channel_exrs", False))

                validation_dir = os.path.join(experiment_base_dir, "validation")
                try:
                    eval_state = ema_states if (ema_states and use_ema_for_validation) else None
                    with _use_models_state_temporarily(unwrapped_models, eval_state):
                        out_path = _render_fibonacci_validation(
                            epoch=start_epoch - 1,
                            output_dir=validation_dir,
                            scene=scene,
                            device=device,
                            sphere_center_t=sphere_center.to(device),
                            sphere_center_np=sphere_center_np,
                            sphere_radius=sphere_radius,
                            bbox_min_t=shell_bbox_min,
                            bbox_max_t=shell_bbox_max,
                            coords_pos=coords_pos,
                            coords_dir=coords_dir,
                            L_int=L_int_global.detach().cpu(),
                            models=unwrapped_models,
                            training_modes=training_modes,
                            model_channel_conditioning=model_channel_conditioning,
                            model_hemisphere_conditioning=model_hemisphere_conditioning,
                            hemisphere_nets=unwrapped_hemisphere_nets,
                            model_condition_dims=model_condition_dims,
                            model_hemisphere_base_dims=model_hemisphere_base_dims,
                            eval_tile_size=val_eval_tile_size,
                            num_views=validation_views,
                            height=val_height,
                            width=val_width,
                            ortho_scale=val_ortho_scale,
                            camera_radius=val_camera_radius,
                            camera_model=val_camera_model,
                            fov=val_fov,
                            px_camera_model=val_px_camera_model,
                            ray_tile_size=val_ray_tile_size,
                            mask_with_scene_intersect=val_mask_with_scene,
                            dir_world_space=dir_world_space,
                            dir_frame_mode=dir_frame_mode,
                            px_grid_in=px_grid,
                            spp=val_spp,
                            seed=val_seed,
                            use_epoch_seed=val_use_epoch_seed,
                            render_dir_maps=val_dir_maps,
                            fixed_points=val_fixed_points,
                            save_channel_exrs=val_save_channel_exrs,
                            save_cos_map=apply_cosine_correction and (not validation_cos_saved),
                        )
                    if "inv_cosine" in out_path:
                        validation_cos_saved = True
                    if "radiance" in out_path:
                        log_print(f"[Validation] Saved initial fibonacci scene grid to {out_path['radiance']}", accelerator)
                    if "p_w_given_x" in out_path:
                        log_print(f"[Validation] Saved p(w|x) grid to {out_path['p_w_given_x']}", accelerator)
                    if "p_omega_dir_maps" in out_path:
                        log_print(f"[Validation] Saved p(omega|x) dir maps to {out_path['p_omega_dir_maps']}", accelerator)
                    if "p_w_dir_maps" in out_path:
                        log_print(f"[Validation] Saved p(w|x) dir maps to {out_path['p_w_dir_maps']}", accelerator)
                    if "p_hem_given_x" in out_path:
                        log_print(f"[Validation] Saved p(hem|x) grid to {out_path['p_hem_given_x']}", accelerator)
                    if "radiance_px" in out_path:
                        log_print(f"[Validation] Saved radiance (p(x) * p(w|x) * L_int) grid to {out_path['radiance_px']}", accelerator)
                    if "inv_cosine" in out_path:
                        log_print(f"[Validation] Saved inv-cosine grid to {out_path['inv_cosine']}", accelerator)
                    log_print(f"[Validation] Next validation at epoch multiple of {validation_every} (config: validation_every).", accelerator)
                except Exception as exc:
                    log_print(f"[Validation] Initial render failed: {exc}", accelerator)
            accelerator.wait_for_everyone()
        
        # Log hyperparameters to TensorBoard
        if writer:
            hparam_dict = {
                'lr': args.lr,
                'n_epochs': args.n_epochs,
                'n_layers': args.n_layers,
                'h_dim': args.h_dim,
                'num_samples': args.num_samples,
                'lr_schedule': scheduler_cfg['mode'],
                'lr_warmup_steps': scheduler_cfg['warmup_steps'],
                'lr_warmup_steps_base': scheduler_cfg['warmup_steps_base'],
                'world_size': scheduler_cfg['world_size'],
                'min_lr_ratio': scheduler_cfg['min_lr_ratio'],
                'bbox_multiplier': bbox_multiplier,
                'num_models': num_models,
                'grad_clip_norm': getattr(args, 'grad_clip_norm', 0.0),
                'ema_decay': ema_decay,
                'ema_decay_base': ema_decay_base,
            }
            metric_dict = {'final_loss': 0.0}
            writer.add_hparams(hparam_dict, metric_dict)
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        start_time = time.time()
        
        # Training loop
        if _is_primary_process(accelerator):
            epoch_pbar = tqdm(range(start_epoch, args.n_epochs + 1), desc="Training", unit="epoch")
        else:
            epoch_pbar = range(start_epoch, args.n_epochs + 1)
        
        chunks_per_epoch_base = int(getattr(args, "chunks_per_epoch", 1000))
        chunks_per_epoch = max(1, chunks_per_epoch_base // world_size)  # Scale with number of (GPU) processes
        batch_size = args.online_chunk_size * args.num_chunks  # Process samples in batches
        total_steps = max(1, int(args.n_epochs) * int(chunks_per_epoch))
        global_step = max(0, (int(start_epoch) - 1) * int(chunks_per_epoch))
        use_manual_lr_schedule = scheduler_cfg["mode"] in {"none", "cosine"}
        
        # Track losses for each model
        for epoch in epoch_pbar:
            # Set all models to training mode
            for model_name in model_names:
                models[model_name].train()
            
            total_losses = {name: 0.0 for name in model_names}
            running_avg_losses = {name: 0.0 for name in model_names}
            num_batches = 0
            
            # Create chunk progress bar for this epoch
            if _is_primary_process(accelerator):
                chunks_pbar = tqdm(total=chunks_per_epoch, desc=f"Epoch {epoch}", leave=False, unit="chunks")
            
            # Process chunks
            chunk_idx = 0
            
            # Track when all GPUs need to refill together
            need_refill = torch.tensor([0], device=device, dtype=torch.int32)
            
            while chunk_idx < chunks_per_epoch:
                # Check if this GPU needs a refill
                if gpu_buffer.buffer_pos is None or (gpu_buffer.buffer_idx + batch_size) >= gpu_buffer.buffer_size:
                    need_refill[0] = 1
                else:
                    need_refill[0] = 0
                
                # Synchronize refill check across all GPUs
                # If ANY GPU needs to refill, ALL GPUs refill together
                if accelerator.num_processes > 1:
                    need_refill_all = accelerator.reduce(need_refill, reduction="max")
                    if need_refill_all[0] > 0:
                        # Force refill on all GPUs to stay synchronized
                        gpu_buffer.buffer_idx = gpu_buffer.buffer_size  # Force refill
                else:
                    need_refill_all = need_refill
                
                # Get batch from GPU buffer (will auto-refill if needed)
                # This batch is shared across all models
                batch = gpu_buffer.get_batch(batch_size)
                sample_weight = None
                weight_sum = None
                if use_thp_weighted:
                    sample_weight = batch.get("photon_weight", None)
                    if sample_weight is None:
                        raise RuntimeError("photon_weight missing from GPU buffer; weighted MLE requires traced sample weights.")
                    sample_weight = sample_weight.reshape(-1)
                    weight_sum = torch.clamp(sample_weight.sum(), min=1e-12)
                lr_scale = _lr_scale_at_step(global_step, total_steps, scheduler_cfg)
                # Train each model with the same batch (but prepare data per-model)
                current_losses = {}
                for model_name in model_names:
                    model = models[model_name]
                    optimizer = optimizers[model_name]
                    if use_manual_lr_schedule:
                        _set_optimizer_lr(optimizer, float(model_lrs[model_name]) * float(lr_scale))
                    hem_net = hemisphere_nets.get(model_name, None)
                    hem_optimizer = hemisphere_optimizers.get(model_name, None)
                    if use_manual_lr_schedule and hem_optimizer is not None:
                        _set_optimizer_lr(hem_optimizer, float(hemisphere_lrs[model_name]) * float(lr_scale))
                    training_mode = training_modes[model_name]
                    use_channel_conditioning = model_channel_conditioning[model_name]
                    use_hemisphere_conditioning = model_hemisphere_conditioning[model_name]
                    
                    # Prepare target samples and condition for this model's training mode
                    target_samples, condition, aux = prepare_batch_for_model(
                        batch,
                        training_mode,
                        use_channel_conditioning,
                        condition_dim=model_condition_dims.get(model_name),
                        dir_mode=str(coords_dir).lower(),
                        hemisphere_conditioning=use_hemisphere_conditioning,
                        hemisphere_base_dim=model_hemisphere_base_dims.get(model_name),
                    )
                    
                    # Forward pass
                    log_pdf = model(target_samples, c=condition)
                    if dual_disk_mode:
                        if hem_net is None:
                            raise RuntimeError(f"[{model_name}] Missing hemisphere network in dual-disk mode.")
                        hem_label = aux.get("hemisphere_label", None)
                        hem_cond_base = aux.get("hemisphere_condition_base", None)
                        ch_mask = aux.get("ch_mask", None)
                        if hem_label is None or hem_cond_base is None or ch_mask is None:
                            raise RuntimeError(f"[{model_name}] Missing dual-disk hemisphere training inputs.")
                        log_phem = _log_prob_hemisphere(
                            hem_net,
                            cond_base=hem_cond_base,
                            ch_scalar=ch_mask,
                            hemisphere_label=hem_label,
                        )
                        if use_thp_weighted:
                            loss = -(((log_pdf + log_phem) * sample_weight).sum() / weight_sum) * args.loss_scale
                        else:
                            loss = -(log_pdf + log_phem).mean() * args.loss_scale
                    else:
                        if use_thp_weighted:
                            loss = -((log_pdf * sample_weight).sum() / weight_sum) * args.loss_scale
                        else:
                            loss = -log_pdf.mean() * args.loss_scale
                    
                    # Backward pass
                    accelerator.backward(loss)
                    
                    # Gradient clipping
                    if args.grad_clip_norm > 0 and accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
                        if hem_net is not None:
                            accelerator.clip_grad_norm_(hem_net.parameters(), max_norm=args.grad_clip_norm)
                    
                    optimizer.step()
                    optimizer.zero_grad()
                    if hem_optimizer is not None:
                        hem_optimizer.step()
                        hem_optimizer.zero_grad()
                    if ema_states:
                        _update_ema_state(unwrapped_models[model_name], ema_states.get(model_name), ema_decay)
                    
                    # Track loss for this model
                    current_loss = loss.item()
                    current_losses[model_name] = current_loss
                    total_losses[model_name] += current_loss
                    running_avg_losses[model_name] = (
                        (running_avg_losses[model_name] * num_batches + current_loss) / (num_batches + 1)
                    )
                
                num_batches += 1
                chunk_idx += 1
                global_step += 1
                
                # Update chunk progress bar
                if _is_primary_process(accelerator):
                    chunks_pbar.update(1)
                    L_int = gpu_buffer.get_L_int()
                    # Show combined loss info for multi-model, or single loss for single model
                    if is_multi_model:
                        loss_strs = [f"{name[:8]}:{running_avg_losses[name]:.4f}" for name in model_names]
                        chunks_pbar.set_postfix({
                            'Losses': ' | '.join(loss_strs),
                            'L_int': f"[{L_int[0].item():.1f}, {L_int[1].item():.1f}, {L_int[2].item():.1f}]"
                        })
                    else:
                        model_name = model_names[0]
                        chunks_pbar.set_postfix({
                            'Loss': f'{running_avg_losses[model_name]:.4f}',
                            'Current': f'{current_losses[model_name]:.4f}',
                            'L_int': f"[{L_int[0].item():.1f}, {L_int[1].item():.1f}, {L_int[2].item():.1f}]"
                        })
            
            # Close chunk progress bar
            if _is_primary_process(accelerator):
                chunks_pbar.close()
            
            # Compute average losses
            avg_losses = {name: total_losses[name] / num_batches for name in model_names}
            
            # Update learning rate schedulers and collect current LRs
            current_lrs = {}
            current_hem_lrs = {}
            for model_name in model_names:
                scheduler = schedulers[model_name]
                optimizer = optimizers[model_name]
                if scheduler is not None:
                    if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(avg_losses[model_name])
                    else:
                        scheduler.step()
                current_lrs[model_name] = optimizer.param_groups[0]['lr']
                hem_scheduler = hemisphere_schedulers.get(model_name, None)
                hem_optimizer = hemisphere_optimizers.get(model_name, None)
                if hem_scheduler is not None:
                    if isinstance(hem_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        hem_scheduler.step(avg_losses[model_name])
                    else:
                        hem_scheduler.step()
                if hem_optimizer is not None:
                    current_hem_lrs[model_name] = hem_optimizer.param_groups[0]['lr']
            
            # Log to TensorBoard
            if writer and _is_primary_process(accelerator):
                for model_name in model_names:
                    tag_prefix = f"{model_name}/" if is_multi_model else ""
                    writer.add_scalar(f'{tag_prefix}Loss/train', avg_losses[model_name], epoch)
                    writer.add_scalar(f'{tag_prefix}Learning_Rate', current_lrs[model_name], epoch)
                    if model_name in current_hem_lrs:
                        writer.add_scalar(f'{tag_prefix}Hemisphere_Learning_Rate', current_hem_lrs[model_name], epoch)
                
                writer.add_scalar('Buffer/total_generated', gpu_buffer.total_generated, epoch)
                L_int = gpu_buffer.get_L_int()
                for c in range(3):
                    writer.add_scalar(f'L_int/channel_{c}', L_int[c].item(), epoch)
            
            # Progress bar update
            if _is_primary_process(accelerator):
                if is_multi_model:
                    loss_strs = [f"{name[:8]}:{avg_losses[name]:.4f}" for name in model_names]
                    epoch_pbar.set_postfix({'Losses': ' | '.join(loss_strs)})
                    log_tqdm_write(f"Epoch {epoch:3d}/{args.n_epochs}: " + 
                                  " | ".join([f"{name}: Loss={avg_losses[name]:.4f}, LR={current_lrs[name]:.2e}" 
                                             for name in model_names]), accelerator)
                else:
                    model_name = model_names[0]
                    epoch_pbar.set_postfix({
                        'Avg Loss': f'{avg_losses[model_name]:.4f}',
                        'Last Loss': f'{current_losses[model_name]:.4f}',
                        'LR': f'{current_lrs[model_name]:.2e}'
                    })
                    log_tqdm_write(f"Epoch {epoch:3d}/{args.n_epochs}: Avg Loss: {avg_losses[model_name]:.4f}, "
                                  f"Last Loss: {current_losses[model_name]:.4f}, LR: {current_lrs[model_name]:.2e}", accelerator)
            
            # Save checkpoints for each model
            if epoch % args.save_freq == 0:
                if _is_primary_process(accelerator):
                    L_int = gpu_buffer.get_L_int()

                    for model_name in model_names:
                        model_ckpt_dir = checkpoint_dirs[model_name]
                        model_cfg_path = config_paths[model_name]
                        
                        if is_multi_model:
                            checkpoint_path = f"{model_ckpt_dir}/{prefix}_{model_name}_epoch{epoch}.pt"
                        else:
                            checkpoint_path = f"{model_ckpt_dir}/{prefix}_epoch{epoch}.pt"

                        use_ema_ckpt = bool(use_ema_for_checkpoint) and (model_name in ema_states)
                        model_state = (
                            ema_states[model_name]
                            if use_ema_ckpt
                            else unwrapped_models[model_name].state_dict()
                        )
                        
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': _clone_state_dict(model_state),
                            'optimizer_state_dict': optimizers[model_name].state_dict(),
                            'scheduler_state_dict': schedulers[model_name].state_dict() if schedulers[model_name] else None,
                            'loss': avg_losses[model_name],
                            'lr': current_lrs[model_name],
                        }
                        if hemisphere_nets[model_name] is not None:
                            checkpoint['hemisphere_state_dict'] = _clone_state_dict(
                                unwrapped_hemisphere_nets[model_name].state_dict()
                            )
                            checkpoint['hemisphere_optimizer_state_dict'] = hemisphere_optimizers[model_name].state_dict()
                            checkpoint['hemisphere_scheduler_state_dict'] = (
                                hemisphere_schedulers[model_name].state_dict()
                                if hemisphere_schedulers[model_name]
                                else None
                            )
                        torch.save(checkpoint, checkpoint_path)
                        if use_ema_ckpt:
                            log_print(f"[{model_name}] Saved EMA checkpoint to {checkpoint_path}", accelerator)
                        else:
                            log_print(f"[{model_name}] Saved checkpoint to {checkpoint_path}", accelerator)
                        
                        # Update L_int and checkpoint path in config YAML
                        update_config_yaml(
                            model_cfg_path,
                            L_int_tensor=L_int,
                            checkpoint_path=checkpoint_path,
                            model_name=model_name if is_multi_model else None,
                        )
                    
                    log_print(f"Updated L_int in configs: [{L_int[0].item():.3f}, {L_int[1].item():.3f}, {L_int[2].item():.3f}]", accelerator)

            validation_views = int(getattr(args, "validation_fibonacci_views", 0) or 0)
            if validation_views > 0:
                validation_every = int(getattr(args, "validation_every", getattr(args, "save_freq", 1)) or 1)
                if epoch % validation_every == 0:
                    accelerator.wait_for_everyone()
                    px_exr_path = getattr(args, "validation_px_exr", None)
                    if px_grid_cache is None and px_exr_path:
                        px_grid_cache = _load_px_exr(px_exr_path)
                    px_grid = px_grid_cache
                    # Use a consistent L_int estimate across processes.
                    L_int_local = gpu_buffer.get_L_int().to(device=device, dtype=torch.float32)
                    L_int_global = accelerator.reduce(L_int_local, reduction="mean")
                    if _is_primary_process(accelerator):
                        val_height = int(getattr(args, "validation_height", 256))
                        val_width = int(getattr(args, "validation_width", 256))
                        val_ortho_scale = float(getattr(args, "validation_ortho_scale", 1.05))
                        val_camera_radius = getattr(args, "validation_camera_radius", None)
                        val_camera_model = _resolve_validation_camera_model(getattr(args, "validation_camera_model", "orthographic"))
                        val_fov = float(getattr(args, "validation_fov", 60.0))
                        val_px_camera_model = _resolve_validation_camera_model(getattr(args, "validation_px_camera_model", "orthographic"))
                        val_ray_tile_size = int(getattr(args, "validation_ray_tile_size", 65536))
                        val_eval_tile_size = int(getattr(args, "validation_eval_tile_size", 2**18))
                        val_mask_with_scene = bool(getattr(args, "validation_mask_with_scene_intersect", True))
                        val_spp = int(getattr(args, "validation_spp", 1))
                        val_seed = int(getattr(args, "validation_seed", 0))
                        val_use_epoch_seed = bool(getattr(args, "validation_use_epoch_seed", False))
                        val_dir_maps = bool(getattr(args, "validation_dir_map", True))
                        val_fixed_points = bool(getattr(args, "validation_fixed_points", True))
                        val_save_channel_exrs = bool(getattr(args, "validation_save_channel_exrs", False))
                        
                        validation_dir = os.path.join(experiment_base_dir, "validation")
                        try:
                            eval_state = ema_states if (ema_states and use_ema_for_validation) else None
                            with _use_models_state_temporarily(unwrapped_models, eval_state):
                                out_path = _render_fibonacci_validation(
                                    epoch=epoch,
                                    output_dir=validation_dir,
                                    scene=scene,
                                    device=device,
                                    sphere_center_t=sphere_center.to(device),
                                    sphere_center_np=sphere_center_np,
                                    sphere_radius=sphere_radius,
                                    bbox_min_t=shell_bbox_min,
                                    bbox_max_t=shell_bbox_max,
                                    coords_pos=coords_pos,
                                    coords_dir=coords_dir,
                                    L_int=L_int_global.detach().cpu(),
                                    models=unwrapped_models,
                                    training_modes=training_modes,
                                    model_channel_conditioning=model_channel_conditioning,
                                    model_hemisphere_conditioning=model_hemisphere_conditioning,
                                    hemisphere_nets=unwrapped_hemisphere_nets,
                                    model_condition_dims=model_condition_dims,
                                    model_hemisphere_base_dims=model_hemisphere_base_dims,
                                    eval_tile_size=val_eval_tile_size,
                                    num_views=validation_views,
                                    height=val_height,
                                    width=val_width,
                                    ortho_scale=val_ortho_scale,
                                    camera_radius=val_camera_radius,
                                    camera_model=val_camera_model,
                                    fov=val_fov,
                                    px_camera_model=val_px_camera_model,
                                    ray_tile_size=val_ray_tile_size,
                                    mask_with_scene_intersect=val_mask_with_scene,
                                    dir_world_space=dir_world_space,
                                    dir_frame_mode=dir_frame_mode,
                                    px_grid_in=px_grid,
                                    spp=val_spp,
                                    seed=val_seed,
                                    use_epoch_seed=val_use_epoch_seed,
                                    render_dir_maps=val_dir_maps,
                                    fixed_points=val_fixed_points,
                                    save_channel_exrs=val_save_channel_exrs,
                                    save_cos_map=apply_cosine_correction and (not validation_cos_saved),
                                )
                            if "inv_cosine" in out_path:
                                validation_cos_saved = True
                            if "radiance" in out_path:
                                log_print(f"[Validation] Saved fibonacci scene grid to {out_path['radiance']}", accelerator)
                            if "p_w_given_x" in out_path:
                                log_print(f"[Validation] Saved p(w|x) grid to {out_path['p_w_given_x']}", accelerator)
                            if "p_omega_dir_maps" in out_path:
                                log_print(f"[Validation] Saved p(omega|x) dir maps to {out_path['p_omega_dir_maps']}", accelerator)
                            if "p_w_dir_maps" in out_path:
                                log_print(f"[Validation] Saved p(w|x) dir maps to {out_path['p_w_dir_maps']}", accelerator)
                            if "p_hem_given_x" in out_path:
                                log_print(f"[Validation] Saved p(hem|x) grid to {out_path['p_hem_given_x']}", accelerator)
                            if "radiance_px" in out_path:
                                log_print(f"[Validation] Saved radiance (p(x) * p(w|x) * L_int) grid to {out_path['radiance_px']}", accelerator)
                            if "inv_cosine" in out_path:
                                log_print(f"[Validation] Saved inv-cosine grid to {out_path['inv_cosine']}", accelerator)
                        except Exception as exc:
                            log_print(f"[Validation] Failed: {exc}", accelerator)
                    accelerator.wait_for_everyone()
        
        # Training complete
        elapsed_time = time.time() - start_time
        log_print(f"\nTraining completed in {elapsed_time/3600:.2f} hours", accelerator)
        log_print(f"Total samples generated: {gpu_buffer.total_generated}", accelerator)
        
        # Save final models
        if _is_primary_process(accelerator):
            L_int = gpu_buffer.get_L_int()
            
            for model_name in model_names:
                model_ckpt_dir = checkpoint_dirs[model_name]
                model_cfg_path = config_paths[model_name]
                
                if is_multi_model:
                    final_path = f"{model_ckpt_dir}/{prefix}_{model_name}_final.pt"
                else:
                    final_path = f"{model_ckpt_dir}/{prefix}_final.pt"

                use_ema_ckpt = bool(use_ema_for_checkpoint) and (model_name in ema_states)
                model_state = (
                    ema_states[model_name]
                    if use_ema_ckpt
                    else unwrapped_models[model_name].state_dict()
                )
                torch.save({
                    'epoch': args.n_epochs,
                    'model_state_dict': _clone_state_dict(model_state),
                    'optimizer_state_dict': optimizers[model_name].state_dict(),
                    'scheduler_state_dict': schedulers[model_name].state_dict() if schedulers[model_name] else None,
                    'hemisphere_state_dict': (
                        _clone_state_dict(unwrapped_hemisphere_nets[model_name].state_dict())
                        if hemisphere_nets[model_name] is not None
                        else None
                    ),
                    'hemisphere_optimizer_state_dict': (
                        hemisphere_optimizers[model_name].state_dict()
                        if hemisphere_nets[model_name] is not None
                        else None
                    ),
                    'hemisphere_scheduler_state_dict': (
                        hemisphere_schedulers[model_name].state_dict()
                        if hemisphere_nets[model_name] is not None and hemisphere_schedulers[model_name] is not None
                        else None
                    ),
                }, final_path)
                if use_ema_ckpt:
                    log_print(f"[{model_name}] Saved final EMA model to {final_path}", accelerator)
                else:
                    log_print(f"[{model_name}] Saved final model to {final_path}", accelerator)
                
                # Update L_int and checkpoint path in config YAML one final time
                update_config_yaml(
                    model_cfg_path,
                    L_int_tensor=L_int,
                    checkpoint_path=final_path,
                    model_name=model_name if is_multi_model else None,
                )
            
            log_print(f"Final L_int in configs: [{L_int[0].item():.3f}, {L_int[1].item():.3f}, {L_int[2].item():.3f}]", accelerator)
    
    finally:
        if _is_primary_process(accelerator):
            if writer:
                writer.close()
            if log_file_handle:
                log_file_handle.close()


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
