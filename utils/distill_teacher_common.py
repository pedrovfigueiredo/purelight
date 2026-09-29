from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch

from models.distill_torch_tcnn import infer_tcnn_input_dim
from utils.utils_photon_px import estimate_fixed_radius_auto_by_channel as _estimate_fixed_radius_auto_by_channel


@dataclass(frozen=True)
class PhotonDensityOptions:
    knn_k: int
    search_k: int
    use_hemisphere: bool
    photon_two_sided_emitters: bool
    allow_k_eff: bool
    estimator_mode: str
    fixed_radius_auto: bool
    fixed_radius: float | None
    auto_radius_target_neighbors: int
    auto_radius_sample_count: int
    auto_radius_quantile: float
    auto_radius_hemisphere_keep_prob: float
    auto_radius_min: float
    auto_radius_weight_mode: str
    auto_radius_weight_search_k: int | None
    auto_radius_tile_size: int


def load_L_int_from_cfg(args, device: torch.device) -> torch.Tensor:
    L_int_val = getattr(args, "L_int", None)
    if L_int_val is None and hasattr(args, "L_int_0"):
        L_int_val = getattr(args, "L_int_0")
    if L_int_val is None:
        L_int_val = [1.0, 1.0, 1.0]
    if not isinstance(L_int_val, (list, tuple, torch.Tensor, np.ndarray)):
        L_int_val = [float(L_int_val)] * 3
    L_int = torch.tensor(L_int_val, device=device, dtype=torch.float32)
    if L_int.numel() == 1:
        L_int = L_int.repeat(3)
    return L_int


def select_conditional_model(models_dict: dict) -> Tuple[torch.nn.Module, dict]:
    # Prefer conditional direction models (samples_dim=2, condition_dim in (3,5,6)).
    for _, (model, cfg) in models_dict.items():
        samples_dim = int(cfg.get("samples_dim", 0))
        condition_dim = int(cfg.get("condition_dim", 0))
        if samples_dim == 2 and condition_dim in (3, 5, 6):
            return model, cfg
    # Fallback: any model with log_prob.
    for _, (model, cfg) in models_dict.items():
        if hasattr(model, "log_prob"):
            return model, cfg
    raise RuntimeError("No suitable NF model found (needs samples_dim=2 and condition_dim in {3,5,6}).")


def load_model_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> dict:
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    return ckpt


def log_prob_tiled(model, x, cond, tile_size: int):
    n = int(x.shape[0])
    if tile_size is None or tile_size <= 0:
        tile_size = n
    out = []
    for start in range(0, n, tile_size):
        end = min(n, start + tile_size)
        with torch.no_grad():
            out.append(model.log_prob(x=x[start:end], c=None if cond is None else cond[start:end]))
    return torch.cat(out, dim=0)


def add_teacher_photon_density_args(
    parser: argparse.ArgumentParser,
    *,
    include_two_sided_emitters: bool = True,
) -> None:
    parser.add_argument("--knn_k", type=int, default=None)
    parser.add_argument("--knn_search_k", type=int, default=None)
    parser.add_argument("--use_hemisphere", type=parse_bool_arg, default=None)
    if include_two_sided_emitters:
        parser.add_argument("--photon_two_sided_emitters", type=parse_bool_arg, default=None)
    parser.add_argument("--allow_k_eff", type=parse_bool_arg, default=None)
    parser.add_argument(
        "--photon_px_estimator",
        type=str,
        choices=["knn", "fixed_radius", "fixed", "radius"],
        default=None,
    )
    parser.add_argument(
        "--photon_fixed_radius",
        type=str,
        default=None,
        help="Fixed-radius estimator radius (>0) or 'auto'.",
    )
    parser.add_argument("--photon_fixed_radius_auto_k", type=int, default=None)
    parser.add_argument("--photon_fixed_radius_auto_samples", type=int, default=None)
    parser.add_argument("--photon_fixed_radius_auto_quantile", type=float, default=None)
    parser.add_argument("--photon_fixed_radius_auto_hemisphere_keep_prob", type=float, default=None)
    parser.add_argument("--photon_fixed_radius_auto_min", type=float, default=None)
    parser.add_argument(
        "--photon_fixed_radius_auto_weight_mode",
        choices=["auto", "count", "weight_mass", "weight_ess"],
        default=None,
        help=(
            "Auto-radius calibration mode. 'count' is legacy raw-neighbor count; "
            "'weight_mass' uses cumulative photon weight; 'weight_ess' uses cumulative weighted ESS. "
            "'auto' uses weight_mass when weights are available, otherwise count."
        ),
    )
    parser.add_argument("--photon_fixed_radius_auto_weight_search_k", type=int, default=None)
    parser.add_argument("--photon_fixed_radius_auto_tile_size", type=int, default=None)


def _cli_or_cfg(cli, args, cli_name: str, cfg_name: str, default):
    cli_value = getattr(cli, cli_name, None)
    if cli_value is not None:
        return cli_value
    return getattr(args, cfg_name, default)


def resolve_teacher_photon_density_options(cli, args) -> PhotonDensityOptions:
    knn_k = int(_cli_or_cfg(cli, args, "knn_k", "photon_knn_k", 50))
    search_k = int(_cli_or_cfg(cli, args, "knn_search_k", "photon_knn_search_k", knn_k * 4))
    use_hemisphere = bool(_cli_or_cfg(cli, args, "use_hemisphere", "photon_use_hemisphere_filter", True))
    photon_two_sided_emitters = bool(
        _cli_or_cfg(cli, args, "photon_two_sided_emitters", "photon_two_sided_emitters", False)
    )
    if photon_two_sided_emitters:
        use_hemisphere = False
    allow_k_eff = bool(_cli_or_cfg(cli, args, "allow_k_eff", "photon_allow_k_eff", True))

    estimator_mode = str(_cli_or_cfg(cli, args, "photon_px_estimator", "photon_px_estimator", "knn")).strip().lower()
    if estimator_mode in {"fixed", "radius"}:
        estimator_mode = "fixed_radius"
    if estimator_mode not in {"knn", "fixed_radius"}:
        raise ValueError("photon_px_estimator must be one of: knn, fixed_radius")

    fixed_radius_raw = _cli_or_cfg(cli, args, "photon_fixed_radius", "photon_fixed_radius", None)
    fixed_radius_auto = False
    fixed_radius = None
    if estimator_mode == "fixed_radius":
        if fixed_radius_raw is None:
            fixed_radius_auto = True
        else:
            fixed_radius_str = str(fixed_radius_raw).strip().lower()
            if fixed_radius_str in {"", "auto", "none"}:
                fixed_radius_auto = True
            else:
                fixed_radius = float(fixed_radius_raw)
                if (not np.isfinite(fixed_radius)) or fixed_radius <= 0.0:
                    raise ValueError("photon_fixed_radius must be > 0 when photon_px_estimator='fixed_radius'.")

    auto_radius_target_neighbors = int(
        _cli_or_cfg(cli, args, "photon_fixed_radius_auto_k", "photon_fixed_radius_auto_k", 100)
    )
    auto_radius_sample_count = int(
        _cli_or_cfg(cli, args, "photon_fixed_radius_auto_samples", "photon_fixed_radius_auto_samples", 8192)
    )
    auto_radius_quantile = float(
        _cli_or_cfg(cli, args, "photon_fixed_radius_auto_quantile", "photon_fixed_radius_auto_quantile", 0.5)
    )
    auto_radius_hemisphere_keep_prob = float(
        _cli_or_cfg(
            cli,
            args,
            "photon_fixed_radius_auto_hemisphere_keep_prob",
            "photon_fixed_radius_auto_hemisphere_keep_prob",
            0.5,
        )
    )
    auto_radius_min = float(
        _cli_or_cfg(cli, args, "photon_fixed_radius_auto_min", "photon_fixed_radius_auto_min", 1e-6)
    )
    auto_radius_weight_mode = str(
        _cli_or_cfg(
            cli,
            args,
            "photon_fixed_radius_auto_weight_mode",
            "photon_fixed_radius_auto_weight_mode",
            "auto",
        )
    ).strip().lower()
    if auto_radius_weight_mode not in {"auto", "count", "weight_mass", "weight_ess"}:
        raise ValueError(
            "photon_fixed_radius_auto_weight_mode must be one of: auto, count, weight_mass, weight_ess"
        )
    auto_radius_weight_search_k_raw = _cli_or_cfg(
        cli,
        args,
        "photon_fixed_radius_auto_weight_search_k",
        "photon_fixed_radius_auto_weight_search_k",
        None,
    )
    auto_radius_weight_search_k = (
        None if auto_radius_weight_search_k_raw is None else int(auto_radius_weight_search_k_raw)
    )
    auto_radius_tile_size = int(
        _cli_or_cfg(cli, args, "photon_fixed_radius_auto_tile_size", "photon_fixed_radius_auto_tile_size", 512)
    )

    if estimator_mode == "fixed_radius" and fixed_radius_auto:
        if auto_radius_target_neighbors <= 0:
            raise ValueError("photon_fixed_radius_auto_k must be > 0.")
        if auto_radius_sample_count <= 0:
            raise ValueError("photon_fixed_radius_auto_samples must be > 0.")
        if auto_radius_weight_search_k is not None and auto_radius_weight_search_k <= 0:
            raise ValueError("photon_fixed_radius_auto_weight_search_k must be > 0 when provided.")
        if auto_radius_tile_size <= 0:
            raise ValueError("photon_fixed_radius_auto_tile_size must be > 0.")

    return PhotonDensityOptions(
        knn_k=knn_k,
        search_k=search_k,
        use_hemisphere=use_hemisphere,
        photon_two_sided_emitters=photon_two_sided_emitters,
        allow_k_eff=allow_k_eff,
        estimator_mode=estimator_mode,
        fixed_radius_auto=fixed_radius_auto,
        fixed_radius=fixed_radius,
        auto_radius_target_neighbors=auto_radius_target_neighbors,
        auto_radius_sample_count=auto_radius_sample_count,
        auto_radius_quantile=auto_radius_quantile,
        auto_radius_hemisphere_keep_prob=auto_radius_hemisphere_keep_prob,
        auto_radius_min=auto_radius_min,
        auto_radius_weight_mode=auto_radius_weight_mode,
        auto_radius_weight_search_k=auto_radius_weight_search_k,
        auto_radius_tile_size=auto_radius_tile_size,
    )


def resolve_teacher_fixed_radius_by_channel(
    options: PhotonDensityOptions,
    *,
    trees: Sequence,
    photon_positions: Sequence[np.ndarray],
    photon_weights: Sequence[np.ndarray] | None = None,
) -> list[float] | None:
    if options.estimator_mode != "fixed_radius":
        return None
    if options.fixed_radius_auto:
        return _estimate_fixed_radius_auto_by_channel(
            trees=list(trees),
            photon_positions=list(photon_positions),
            target_neighbors=options.auto_radius_target_neighbors,
            sample_count=options.auto_radius_sample_count,
            quantile=options.auto_radius_quantile,
            use_hemisphere=options.use_hemisphere,
            hemisphere_keep_prob=options.auto_radius_hemisphere_keep_prob,
            min_radius=options.auto_radius_min,
            photon_weights=None if photon_weights is None else list(photon_weights),
            weight_mode=options.auto_radius_weight_mode,
            weight_search_k=options.auto_radius_weight_search_k,
            tile_size=options.auto_radius_tile_size,
        )
    return [float(options.fixed_radius)] * 3


def format_teacher_photon_density_logs(
    options: PhotonDensityOptions,
    fixed_radius_by_ch: Sequence[float] | None = None,
) -> list[str]:
    fixed_radius_value = "auto" if options.fixed_radius_auto else options.fixed_radius
    lines = [
        (
            f"[PhotonDensity] estimator={options.estimator_mode} "
            f"k={options.knn_k} search_k={options.search_k} "
            f"hemisphere={options.use_hemisphere} k_eff={options.allow_k_eff} "
            f"fixed_radius={fixed_radius_value}"
        )
    ]
    if fixed_radius_by_ch is not None and len(fixed_radius_by_ch) >= 3:
        lines.append(
            f"[PhotonDensity] fixed_radius_by_ch: "
            f"R={float(fixed_radius_by_ch[0]):.6g} "
            f"G={float(fixed_radius_by_ch[1]):.6g} "
            f"B={float(fixed_radius_by_ch[2]):.6g}"
        )
    if options.fixed_radius_auto:
        lines.append(
            f"[PhotonDensity] auto_radius_weight_mode={options.auto_radius_weight_mode} "
            f"weight_search_k={options.auto_radius_weight_search_k} "
            f"tile_size={options.auto_radius_tile_size}"
        )
    return lines


def resolve_cfg_relative_path(path_value: str, cfg_path: str | None = None, repo_root: str | None = None) -> str:
    raw = str(path_value or "").strip()
    if not raw:
        return raw

    p = Path(raw)
    if repo_root is None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_root_path = Path(repo_root)

    candidates = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(Path.cwd() / p)
        if cfg_path:
            candidates.append(Path(cfg_path).resolve().parent / p)
        candidates.append(repo_root_path / p)
        candidates.append(repo_root_path / "configs" / p)

    seen = set()
    for cand in candidates:
        resolved = cand.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if resolved.exists():
            return key

    if not p.is_absolute() and cfg_path:
        return str((Path(cfg_path).resolve().parent / p).resolve())
    return str(p.resolve() if not p.is_absolute() else p)


def resolve_hemisphere_base_dim(condition_dim: int, hem_tcnn_cfg: dict | None) -> int:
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


def build_hemisphere_net_input(cond_base: torch.Tensor, ch_scalar: torch.Tensor) -> torch.Tensor:
    cond01 = torch.clamp((cond_base * 0.5) + 0.5, 0.0, 1.0)
    return torch.cat([cond01, ch_scalar], dim=-1)


def log_prob_hemisphere(
    hemisphere_net: torch.nn.Module,
    cond_base: torch.Tensor,
    ch_scalar: torch.Tensor,
    hemisphere_label: torch.Tensor,
) -> torch.Tensor:
    inp = build_hemisphere_net_input(cond_base, ch_scalar)
    logits = hemisphere_net(inp).squeeze(-1)
    p_aligned = torch.sigmoid(logits)
    hem = hemisphere_label.long()
    p = torch.where(hem == 0, p_aligned, 1.0 - p_aligned)
    return torch.log(torch.clamp(p, min=1e-8))


def log_prob_hemisphere_tiled(
    hemisphere_net: torch.nn.Module,
    cond_base: torch.Tensor,
    ch_scalar: torch.Tensor,
    hemisphere_label: torch.Tensor,
    tile_size: int,
) -> torch.Tensor:
    n = int(cond_base.shape[0])
    if tile_size is None or tile_size <= 0:
        tile_size = n
    out = []
    for start in range(0, n, tile_size):
        end = min(n, start + tile_size)
        with torch.no_grad():
            out.append(
                log_prob_hemisphere(
                    hemisphere_net=hemisphere_net,
                    cond_base=cond_base[start:end],
                    ch_scalar=ch_scalar[start:end],
                    hemisphere_label=hemisphere_label[start:end],
                )
            )
    return torch.cat(out, dim=0)


def parse_bool_arg(value):
    if isinstance(value, bool):
        return value
    txt = str(value).strip().lower()
    if txt in {"1", "true", "yes", "y", "on"}:
        return True
    if txt in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got '{value}'.")
