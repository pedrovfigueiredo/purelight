from __future__ import annotations

import os
from pathlib import Path
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import torch
import torch.nn.functional as F
from drjit.auto.ad import TensorXf

from configs.config_namespace import CfgNamespace, load_models_from_config, load_yaml
from utils.photon_kdtree_cache import (
    build_kdtrees,
    default_kdtree_dir,
    load_kdtrees,
    parse_epoch_from_path,
    resolve_kdtree_path,
)
from utils.uv_atlas_utils import (
    build_scene_to_atlas_mapping_sig_tensors,
    build_uv_island_mask,
    get_jacobian_for_triangles,
    load_atlas,
    map_positions_to_uv_atlas,
    translate_scene_to_atlas_indices,
)
from utils.importance_sampling_sphcap import (
    build_condition as build_sphcap_condition,
    cap_dir_to_uv,
    cap_uv_jacobian,
    cap_uv_to_dir,
    perspective_dir_to_uv,
    perspective_uv_jacobian,
    perspective_uv_to_dir,
    resolve_cap_parameterization,
    resolve_proposal_domain,
    theta_c_from_point,
)
from models.distill_torch_tcnn import (
    TorchDistillTCNNChannelOneHot,
    infer_tcnn_input_dim,
    load_tcnn_config,
)
from utils.utils import (
    bounding_sphere_from_vertices,
    kdir_from_coords_torch,
    map_directions_to_2D_torch,
    map_directions_to_dual_disk_orthographic_torch,
    map_world_dirs_to_uv_torch,
    resolve_dir_frame_mode,
)

from .model_io import (
    LOG_PRED_MAX,
    SPHERE_RADIUS_SHELL_MULTIPLIER,
    _compute_emitter_ext_norm_matrix,
    _counts_to_pdf,
    _estimate_px_batch,
    _estimate_fixed_radius_auto_by_channel,
    _load_L_int_from_cfg,
    _load_model_checkpoint,
    _log_prob_tiled,
    _lookup_pdf_uv,
    _lookup_pdf_uv_bilinear,
    _resolve_atlas_path,
    _resolve_latest_ckpt_path,
    _resolve_path,
    _select_conditional_model,
    _select_latest_by_pattern,
    _shape_signature,
    _student_log_pred,
)

mi.set_variant("cuda_ad_rgb")


def _torch_to_tensorxf(matrix: torch.Tensor) -> TensorXf:
    array = np.asarray(matrix.detach().cpu().numpy(), dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    return TensorXf(np.ascontiguousarray(array.T))


def _tensorxf_to_torch(matrix: TensorXf, *, device: torch.device) -> torch.Tensor:
    array = np.asarray(matrix.numpy(), dtype=np.float32).T.copy()
    return torch.from_numpy(array).to(device=device)


class StudentRadianceEvaluator:
    def __init__(
        self,
        *,
        net: torch.nn.Module | None,
        device: torch.device,
        max_batch: int,
        center: torch.Tensor,
        emitter_radius: float,
        bbox_min: torch.Tensor,
        bbox_span: torch.Tensor,
        student_arch: str,
        student_normal_conditioning_mode: str,
        student_tcnn_input_mode: str,
        radiance_scale: float,
        radius_compensation: float,
        collect_query_stats: bool,
        timing_enabled: bool,
    ) -> None:
        self.net = net
        self.device = device
        self.max_batch = int(max_batch)
        self.center = center
        self.emitter_radius = float(emitter_radius)
        self.bbox_min = bbox_min
        self.bbox_span = bbox_span
        self.student_arch = str(student_arch)
        self.student_normal_conditioning_mode = str(student_normal_conditioning_mode)
        self.student_tcnn_input_mode = str(student_tcnn_input_mode)
        self.radiance_scale = float(radiance_scale)
        self.radius_compensation = float(radius_compensation)
        self.collect_query_stats = bool(collect_query_stats)
        self.timing_enabled = bool(timing_enabled)
        self._total_student_queries = 0
        self._finite_student_queries = 0
        self._outside_student_queries = 0
        self._outside_finite_student_queries = 0
        self._invalid_student_queries = 0
        self._first_outside_hit = None
        self._first_invalid_hit = None
        self._source_stats: dict[str, dict[str, int]] = {}
        self._timing_eval_calls = 0
        self._timing_eval_seconds = 0.0

    def is_enabled(self) -> bool:
        return self.net is not None

    @torch.no_grad()
    def evaluate(
        self,
        intersection_pos: torch.Tensor,
        world_dirs: torch.Tensor,
        normals: torch.Tensor,
        *,
        coords_dir: str,
        dir_space: str,
        dir_frame_mode: str,
        mode: str,
        source: str = "unknown",
        active_mask: torch.Tensor | None = None,
        assume_valid_inputs: bool = False,
        bbox_min_override: torch.Tensor | None = None,
        bbox_span_override: torch.Tensor | None = None,
        shell_center_override: torch.Tensor | None = None,
        emitter_radius_override: torch.Tensor | None = None,
        radius_compensation_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.net is None:
            raise RuntimeError("Student evaluation requested but no student model is loaded.")

        start_time = time.perf_counter() if self.timing_enabled else None
        try:
            n_valid = int(intersection_pos.shape[0])
            if active_mask is not None:
                active_mask = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
                if int(active_mask.shape[0]) != n_valid:
                    raise ValueError(
                        "active_mask length mismatch in StudentRadianceEvaluator.evaluate: "
                        f"got {active_mask.shape[0]}, expected {n_valid}."
                    )
            # Per-row overrides for multi-instance: when provided, each is shape (n_valid, 3).
            use_per_row = bbox_min_override is not None
            if use_per_row:
                if bbox_span_override is None or shell_center_override is None:
                    raise ValueError(
                        "bbox_span_override and shell_center_override must be provided "
                        "alongside bbox_min_override for per-row overrides."
                    )
                if (
                    bbox_min_override.shape[0] != n_valid
                    or bbox_span_override.shape[0] != n_valid
                    or shell_center_override.shape[0] != n_valid
                ):
                    raise ValueError(
                        "Per-row overrides must have leading dim equal to intersection_pos."
                    )
                if emitter_radius_override is None or emitter_radius_override.shape[0] != n_valid:
                    raise ValueError(
                        "emitter_radius_override must be provided with leading dim equal to "
                        "intersection_pos when per-row overrides are used."
                    )

            pred = torch.empty((n_valid, 3), device=self.device, dtype=torch.float32)
            max_batch = self.max_batch if self.max_batch > 0 else n_valid

            for start in range(0, n_valid, max_batch):
                end = min(n_valid, start + max_batch)
                pos = intersection_pos[start:end]
                dir_vec = world_dirs[start:end]
                nrm_vec = normals[start:end]
                if use_per_row:
                    bbox_min_chunk = bbox_min_override[start:end]
                    bbox_span_chunk = bbox_span_override[start:end]
                    shell_center_chunk = shell_center_override[start:end]
                else:
                    bbox_min_chunk = self.bbox_min
                    bbox_span_chunk = self.bbox_span
                    shell_center_chunk = self.center
                bbox_max_chunk = bbox_min_chunk + bbox_span_chunk
                chunk_active = (
                    active_mask[start:end]
                    if active_mask is not None
                    else torch.ones(pos.shape[0], dtype=torch.bool, device=self.device)
                )

                if assume_valid_inputs:
                    inside_mask = chunk_active
                    if self.collect_query_stats:
                        chunk_total = int(chunk_active.sum().item())
                        self._total_student_queries += chunk_total
                        self._finite_student_queries += chunk_total
                        src = self._source_stats.setdefault(
                            str(source),
                            {"total": 0, "outside_finite": 0, "invalid_nonfinite": 0},
                        )
                        src["total"] += chunk_total
                else:
                    finite_mask = torch.isfinite(pos).all(dim=-1)
                    pos_norm = (pos - bbox_min_chunk) / bbox_span_chunk
                    inside_bbox_mask = ((pos_norm >= 0.0) & (pos_norm <= 1.0)).all(dim=-1)
                    inside_mask = chunk_active & finite_mask & inside_bbox_mask
                    outside_finite_mask = chunk_active & finite_mask & (~inside_bbox_mask)
                    invalid_mask = chunk_active & (~finite_mask)

                    if self.collect_query_stats:
                        outside_count = int(outside_finite_mask.sum().item())
                        invalid_count = int(invalid_mask.sum().item())
                        finite_count = int((finite_mask & chunk_active).sum().item())
                        chunk_total = int(chunk_active.sum().item())
                        self._total_student_queries += chunk_total
                        self._finite_student_queries += finite_count
                        self._outside_finite_student_queries += outside_count
                        self._invalid_student_queries += invalid_count
                        self._outside_student_queries += outside_count + invalid_count
                        src = self._source_stats.setdefault(
                            str(source),
                            {"total": 0, "outside_finite": 0, "invalid_nonfinite": 0},
                        )
                        src["total"] += chunk_total
                        src["outside_finite"] += outside_count
                        src["invalid_nonfinite"] += invalid_count
                        if outside_count > 0 and self._first_outside_hit is None:
                            bad_idx = torch.nonzero(outside_finite_mask, as_tuple=False)[0, 0]
                            self._first_outside_hit = pos[bad_idx].detach().cpu().numpy()
                        if invalid_count > 0 and self._first_invalid_hit is None:
                            bad_idx = torch.nonzero(invalid_mask, as_tuple=False)[0, 0]
                            self._first_invalid_hit = pos[bad_idx].detach().cpu().numpy()

                chunk_pred = torch.zeros((end - start, 3), device=self.device, dtype=torch.float32)
                if bool(torch.any(inside_mask)):
                    pos_in = pos[inside_mask]
                    dir_in = dir_vec[inside_mask]
                    nrm_in = nrm_vec[inside_mask]
                    if use_per_row:
                        bbox_min_in = bbox_min_chunk[inside_mask]
                        bbox_span_in = bbox_span_chunk[inside_mask]
                        bbox_max_in = bbox_max_chunk[inside_mask]
                        shell_center_in = shell_center_chunk[inside_mask]
                        emitter_radius_in = emitter_radius_override[start:end][inside_mask]
                    else:
                        bbox_min_in = bbox_min_chunk
                        bbox_span_in = bbox_span_chunk
                        bbox_max_in = bbox_max_chunk
                        shell_center_in = shell_center_chunk
                        emitter_radius_in = self.emitter_radius
                    if not assume_valid_inputs:
                        # Guard against tiny floating-point boundary drift.
                        pos_in = torch.minimum(torch.maximum(pos_in, bbox_min_in), bbox_max_in)

                    log_pred = _student_log_pred(
                        net=self.net,
                        student_arch=self.student_arch,
                        normal_conditioning_mode=self.student_normal_conditioning_mode,
                        hit_pos_t=pos_in,
                        ray_dir_t=dir_in,
                        nrm_t=nrm_in,
                        bbox_min_t=bbox_min_in,
                        bbox_span_t=bbox_span_in,
                        shell_center_t=shell_center_in,
                        emitter_radius_t=emitter_radius_in,
                        coords_dir=coords_dir,
                        dir_space=dir_space,
                        dir_frame_mode=dir_frame_mode,
                        tcnn_input_mode=self.student_tcnn_input_mode,
                    )
                    log_pred = torch.nan_to_num(log_pred, nan=0.0, posinf=LOG_PRED_MAX, neginf=-LOG_PRED_MAX)
                    if mode == "radiance":
                        log_pred = torch.clamp(log_pred, max=LOG_PRED_MAX)
                        chunk_pred[inside_mask] = torch.expm1(log_pred.float()).clamp(min=0.0)
                    elif mode == "transparency":
                        log_pred = torch.clamp(log_pred, -LOG_PRED_MAX, LOG_PRED_MAX)
                        chunk_pred[inside_mask] = torch.sigmoid(log_pred.float())
                    else:
                        raise ValueError(f"Unsupported eval mode '{mode}'")
                pred[start:end] = chunk_pred
        finally:
            if self.timing_enabled and start_time is not None:
                self._timing_eval_calls += 1
                self._timing_eval_seconds += (time.perf_counter() - start_time)

        if mode != "radiance":
            return pred * float(self.radiance_scale)

        if radius_compensation_override is None:
            return pred * float(self.radiance_scale * self.radius_compensation)

        radius_comp_t = radius_compensation_override.to(device=self.device, dtype=pred.dtype).reshape(-1)
        if int(radius_comp_t.shape[0]) == 1:
            radius_comp_t = radius_comp_t.expand(n_valid)
        elif int(radius_comp_t.shape[0]) != int(n_valid):
            raise ValueError(
                "radius_compensation batch mismatch in StudentRadianceEvaluator.evaluate: "
                f"got {int(radius_comp_t.shape[0])}, expected {int(n_valid)}."
            )
        return pred * (radius_comp_t * float(self.radiance_scale)).unsqueeze(-1)

    def bbox_query_stats(self) -> dict:
        if not self.collect_query_stats:
            return {
                "total": 0,
                "finite": 0,
                "outside": 0,
                "frequency": 0.0,
                "outside_finite": 0,
                "outside_finite_frequency": 0.0,
                "invalid_nonfinite": 0,
                "invalid_nonfinite_frequency": 0.0,
                "first_outside_hit": None,
                "first_invalid_hit": None,
                "source_stats": {},
            }
        total = int(self._total_student_queries)
        finite = int(self._finite_student_queries)
        outside = int(self._outside_student_queries)
        outside_finite = int(self._outside_finite_student_queries)
        invalid = int(self._invalid_student_queries)
        freq = (outside / total) if total > 0 else 0.0
        outside_finite_freq = (outside_finite / finite) if finite > 0 else 0.0
        invalid_freq = (invalid / total) if total > 0 else 0.0
        return {
            "total": total,
            "finite": finite,
            "outside": outside,
            "frequency": float(freq),
            "outside_finite": outside_finite,
            "outside_finite_frequency": float(outside_finite_freq),
            "invalid_nonfinite": invalid,
            "invalid_nonfinite_frequency": float(invalid_freq),
            "first_outside_hit": self._first_outside_hit,
            "first_invalid_hit": self._first_invalid_hit,
            "source_stats": dict(self._source_stats),
        }

    def timing_stats(self) -> dict:
        return {
            "eval_calls": int(self._timing_eval_calls),
            "eval_seconds": float(self._timing_eval_seconds),
        }


class LearnedDirectionImportanceSampler:
    def __init__(
        self,
        *,
        ckpt_path: str,
        device: torch.device,
        max_batch: int,
        is_max_batch: int,
        collect_query_stats: bool,
        timing_enabled: bool,
        timing_stages_enabled: bool,
        ckpt_state: str = "auto",
    ) -> None:
        self.ckpt_path = str(ckpt_path)
        self.device = device
        self.max_batch = int(max_batch) if int(max_batch) > 0 else (2**18)
        self.is_max_batch = int(is_max_batch) if int(is_max_batch) > 0 else self.max_batch
        self.collect_query_stats = bool(collect_query_stats)
        self.timing_enabled = bool(timing_enabled)
        self.timing_stages_enabled = bool(timing_stages_enabled)
        self.ckpt_state = self._normalize_ckpt_state(ckpt_state)
        self._warned_invalid_query_points = False
        self._total_queries = 0
        self._finite_queries = 0
        self._outside_queries = 0
        self._outside_finite_queries = 0
        self._invalid_nonfinite_queries = 0
        self._invalid_aux_queries = 0
        self._first_outside_hit = None
        self._first_invalid_hit = None
        self._first_invalid_aux_hit = None
        self._source_stats: dict[str, dict[str, int]] = {}
        self._timing_sample_dirs_calls = 0
        self._timing_sample_dirs_seconds = 0.0
        self._timing_pdf_dirs_calls = 0
        self._timing_pdf_dirs_seconds = 0.0
        self._timing_sample_dirs_stage_mask_valid_seconds = 0.0
        self._timing_sample_dirs_stage_build_condition_seconds = 0.0
        self._timing_sample_dirs_stage_model_sampling_seconds = 0.0
        self._timing_sample_dirs_stage_map_and_pdf_seconds = 0.0

        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(f"Importance-sampling checkpoint not found: {self.ckpt_path}")

        self.cfg_path = self._resolve_cfg_path(self.ckpt_path)
        cfg_raw = load_yaml(str(self.cfg_path))
        self.cfg_raw = cfg_raw if isinstance(cfg_raw, dict) else {}
        self.cfg_xml_file = str(self.cfg_raw.get("xml_file", "") or "")
        self.cfg_distill_ckpt = str(self.cfg_raw.get("distill_ckpt", "") or "")
        self.cfg_distill_coords_dir = str(self.cfg_raw.get("distill_coords_dir", "") or "")
        self.cfg_distill_dir_space = str(self.cfg_raw.get("distill_dir_space", "") or "")
        data_cfg = self.cfg_raw.get("data", {}) if isinstance(self.cfg_raw.get("data", {}), dict) else {}
        self.cfg_sphere_center = data_cfg.get("sphere_center", None)
        self.cfg_sphere_radius = data_cfg.get("sphere_radius", None)
        self.cfg_max_distance_multiplier = data_cfg.get("max_distance_multiplier", None)
        cap_param_cfg = data_cfg.get("cap_parameterization", self.cfg_raw.get("cap_parameterization", None))
        self.cap_parameterization = resolve_cap_parameterization(cap_param_cfg, default="theta")
        rep_cfg = data_cfg.get(
            "importance_sampling_representation",
            self.cfg_raw.get("importance_sampling_representation", "nf"),
        )
        self.importance_sampling_representation = self._normalize_representation(rep_cfg)
        proposal_domain_cfg = data_cfg.get("proposal_domain", self.cfg_raw.get("proposal_domain", None))
        self.proposal_domain = resolve_proposal_domain(proposal_domain_cfg, default="sphcap")
        self.perspective_scale = float(
            data_cfg.get("perspective_scale", self.cfg_raw.get("perspective_scale", 1.0)) or 1.0
        )
        models_dict = load_models_from_config(str(self.cfg_path))
        if len(models_dict) != 1:
            raise ValueError(
                "Importance-sampling config must define exactly one model. "
                f"Found {len(models_dict)} models in {self.cfg_path}."
            )

        (_, (model, model_cfg)), = models_dict.items()
        self.model_cfg = dict(model_cfg)
        self.model_class_path = str(self.model_cfg.get("path", "") or "")
        self.channel_conditioning = bool(self.model_cfg.get("channel_conditioning", False))
        self.channel_num_classes = int(self.model_cfg.get("channel_num_classes", 3) or 3)
        self.model = model
        self._model_is_torch = isinstance(self.model, torch.nn.Module)
        if self._model_is_torch:
            self.model = self.model.to(self.device)
        self.model = self.model.eval()

        if bool(self.model_cfg.get("hemisphere_conditioning", False)):
            raise ValueError("Importance-sampling model with hemisphere_conditioning=true is not supported.")

        self.samples_dim = int(self.model_cfg.get("samples_dim", 0) or 0)
        if self.samples_dim != 2:
            raise ValueError(
                f"Importance-sampling model must have samples_dim=2; got {self.samples_dim}."
            )
        self.condition_dim = int(self.model_cfg.get("condition_dim", 0) or 0)
        self.discrete_grid_resolution = int(self.model_cfg.get("grid_resolution", 0) or 0)
        self.discrete_map_channels = int(self.model_cfg.get("map_channels", 1) or 1)
        if self.importance_sampling_representation == "nf":
            has_nf_api = hasattr(self.model, "sample_logprob") or hasattr(self.model, "sample")
            has_discrete_api = hasattr(self.model, "predict_log_map") or hasattr(self.model, "predict_log_map_drjit")
            if (not has_nf_api) and has_discrete_api:
                print(
                    "[ImportanceSampling] Auto-detected discrete_grid representation from model API "
                    "(config requested 'nf')."
                )
                self.importance_sampling_representation = "discrete_grid"

        include_theta_c_cfg = data_cfg.get("include_theta_c", None) if isinstance(data_cfg, dict) else None
        if include_theta_c_cfg is None:
            include_theta_c = (self.condition_dim == 4)
        else:
            include_theta_c = bool(include_theta_c_cfg)
        self.include_theta_c = include_theta_c

        expected_cond_dim = 4 if self.include_theta_c else 3
        if self.condition_dim != expected_cond_dim:
            raise ValueError(
                f"Importance-sampling condition_dim mismatch: expected {expected_cond_dim} "
                f"(include_theta_c={self.include_theta_c}), got {self.condition_dim}."
            )
        if self.importance_sampling_representation == "discrete_grid":
            if self.discrete_grid_resolution <= 0:
                raise ValueError(
                    "Discrete-grid importance sampling requires model.grid_resolution > 0."
                )
            if self.discrete_map_channels != 1:
                raise ValueError(
                    "Discrete-grid logits+softmax importance sampling expects map_channels=1, "
                    f"got {self.discrete_map_channels}."
                )
        if self.channel_conditioning and (self.importance_sampling_representation != "discrete_grid"):
            raise ValueError(
                "Channel-conditioned importance sampling is supported only for discrete_grid checkpoints."
            )

        ckpt = torch.load(self.ckpt_path, map_location=self.device)
        ckpt_meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) and isinstance(ckpt.get("meta", {}), dict) else {}
        self.discrete_color_target_space = str(
            ckpt_meta.get(
                "target_space",
                self.cfg_raw.get("color_target_space", "pure_radiance_uv_grid"),
            )
            or "pure_radiance_uv_grid"
        ).strip().lower()
        if self.discrete_color_target_space == "appearance_scaled_radiance_perspective_square_grid":
            self.discrete_color_target_space = "pure_radiance_perspective_square_grid"
        if self.discrete_color_target_space not in {
            "pure_radiance_uv_grid",
            "jacobian_weighted_rgb_uv_grid",
            "pure_radiance_perspective_square_grid",
        }:
            raise ValueError(
                f"Unsupported discrete RGB target_space '{self.discrete_color_target_space}'. "
                "Expected one of {'pure_radiance_uv_grid', 'jacobian_weighted_rgb_uv_grid', "
                "'pure_radiance_perspective_square_grid'}."
            )
        if self.is_rgb_discrete_model():
            if self.channel_num_classes != 3:
                raise ValueError(
                    "Color discrete-grid importance sampling expects channel_num_classes=3, "
                    f"got {self.channel_num_classes}."
                )
            if (not self._model_is_torch) and (
                (not hasattr(self.model, "predict_log_rgb_maps"))
                and (not hasattr(self.model, "predict_log_map"))
                and (not hasattr(self.model, "predict_log_map_drjit"))
            ):
                raise ValueError(
                    "Color discrete-grid importance sampling requires either a torch model with "
                    "predict_{log,linear}_map or a Dr.Jit model exposing predict_log_map_drjit. "
                    f"Got model path '{self.model_class_path}'."
                )
        state_dict, state_source = self._select_checkpoint_state_dict(
            ckpt,
            requested_state=self.ckpt_state,
            ckpt_path=self.ckpt_path,
        )
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            incompatible = self.model.load_state_dict(state_dict, strict=False)
            print(
                "[ImportanceSampling] Loaded with non-strict state dict. "
                f"missing_keys={len(incompatible.missing_keys)}, "
                f"unexpected_keys={len(incompatible.unexpected_keys)}"
            )
        self.model.eval()
        if state_source:
            print(f"[ImportanceSampling] loaded_checkpoint_state={state_source}")
        msg = (
            "[ImportanceSampling] representation={rep} cap_parameterization={param} "
            "proposal_domain={domain} perspective_scale={scale:.6g}".format(
                rep=self.importance_sampling_representation,
                param=self.cap_parameterization,
                domain=self.proposal_domain,
                scale=self.perspective_scale,
            )
        )
        if self.is_rgb_discrete_model():
            msg += " channel_conditioning=true target_space={target}".format(
                target=self.discrete_color_target_space,
            )
        print(msg)

    def _accumulate_query_stats(
        self,
        *,
        point: torch.Tensor,
        finite_mask: torch.Tensor,
        inside_mask: torch.Tensor,
        source: str,
        invalid_aux_mask: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> None:
        if not self.collect_query_stats:
            return
        if point.ndim != 2 or point.shape[-1] != 3:
            return

        if active_mask is None:
            active_mask = torch.ones_like(finite_mask, dtype=torch.bool)
        else:
            active_mask = active_mask.to(device=point.device, dtype=torch.bool)

        if invalid_aux_mask is None:
            invalid_aux_mask = torch.zeros_like(finite_mask)

        outside_finite_mask = active_mask & finite_mask & (~inside_mask)
        invalid_nonfinite_mask = active_mask & (~finite_mask)
        invalid_aux_mask = active_mask & invalid_aux_mask & finite_mask & inside_mask

        total_count = int(active_mask.sum().item())
        finite_count = int((active_mask & finite_mask).sum().item())
        outside_finite_count = int(outside_finite_mask.sum().item())
        invalid_nonfinite_count = int(invalid_nonfinite_mask.sum().item())
        invalid_aux_count = int(invalid_aux_mask.sum().item())
        outside_count = outside_finite_count + invalid_nonfinite_count + invalid_aux_count

        self._total_queries += total_count
        self._finite_queries += finite_count
        self._outside_finite_queries += outside_finite_count
        self._invalid_nonfinite_queries += invalid_nonfinite_count
        self._invalid_aux_queries += invalid_aux_count
        self._outside_queries += outside_count

        src = self._source_stats.setdefault(
            str(source),
            {
                "total": 0,
                "outside_finite": 0,
                "invalid_nonfinite": 0,
                "invalid_aux": 0,
            },
        )
        src["total"] += total_count
        src["outside_finite"] += outside_finite_count
        src["invalid_nonfinite"] += invalid_nonfinite_count
        src["invalid_aux"] += invalid_aux_count

        if outside_finite_count > 0 and self._first_outside_hit is None:
            bad_idx = torch.nonzero(outside_finite_mask, as_tuple=False)[0, 0]
            self._first_outside_hit = point[bad_idx].detach().cpu().numpy()
        if invalid_nonfinite_count > 0 and self._first_invalid_hit is None:
            bad_idx = torch.nonzero(invalid_nonfinite_mask, as_tuple=False)[0, 0]
            self._first_invalid_hit = point[bad_idx].detach().cpu().numpy()
        if invalid_aux_count > 0 and self._first_invalid_aux_hit is None:
            bad_idx = torch.nonzero(invalid_aux_mask, as_tuple=False)[0, 0]
            self._first_invalid_aux_hit = point[bad_idx].detach().cpu().numpy()

    def query_stats(self) -> dict:
        if not self.collect_query_stats:
            return {
                "total": 0,
                "finite": 0,
                "outside": 0,
                "frequency": 0.0,
                "outside_finite": 0,
                "outside_finite_frequency": 0.0,
                "invalid_nonfinite": 0,
                "invalid_nonfinite_frequency": 0.0,
                "invalid_aux": 0,
                "invalid_aux_frequency": 0.0,
                "first_outside_hit": None,
                "first_invalid_hit": None,
                "first_invalid_aux_hit": None,
                "source_stats": {},
            }
        total = int(self._total_queries)
        finite = int(self._finite_queries)
        outside = int(self._outside_queries)
        outside_finite = int(self._outside_finite_queries)
        invalid_nonfinite = int(self._invalid_nonfinite_queries)
        invalid_aux = int(self._invalid_aux_queries)
        outside_freq = (outside / total) if total > 0 else 0.0
        outside_finite_freq = (outside_finite / finite) if finite > 0 else 0.0
        invalid_nonfinite_freq = (invalid_nonfinite / total) if total > 0 else 0.0
        invalid_aux_freq = (invalid_aux / total) if total > 0 else 0.0
        return {
            "total": total,
            "finite": finite,
            "outside": outside,
            "frequency": float(outside_freq),
            "outside_finite": outside_finite,
            "outside_finite_frequency": float(outside_finite_freq),
            "invalid_nonfinite": invalid_nonfinite,
            "invalid_nonfinite_frequency": float(invalid_nonfinite_freq),
            "invalid_aux": invalid_aux,
            "invalid_aux_frequency": float(invalid_aux_freq),
            "first_outside_hit": self._first_outside_hit,
            "first_invalid_hit": self._first_invalid_hit,
            "first_invalid_aux_hit": self._first_invalid_aux_hit,
            "source_stats": dict(self._source_stats),
        }

    def timing_stats(self) -> dict:
        out = {
            "sample_dirs_and_pdf": {
                "calls": int(self._timing_sample_dirs_calls),
                "seconds": float(self._timing_sample_dirs_seconds),
            },
            "pdf_dirs": {
                "calls": int(self._timing_pdf_dirs_calls),
                "seconds": float(self._timing_pdf_dirs_seconds),
            },
        }
        if self.timing_stages_enabled:
            out["sample_dirs_and_pdf_stages"] = {
                "mask_valid": float(self._timing_sample_dirs_stage_mask_valid_seconds),
                "build_condition": float(self._timing_sample_dirs_stage_build_condition_seconds),
                "model_sampling": float(self._timing_sample_dirs_stage_model_sampling_seconds),
                "map_and_pdf": float(self._timing_sample_dirs_stage_map_and_pdf_seconds),
            }
        return out

    def log_runtime_alignment(
        self,
        *,
        runtime_emitter_path: str,
        runtime_distilled_ckpt_path: str,
        runtime_max_distance_ratio: float,
        runtime_emitter_radius: float,
        runtime_distill_coords_dir: str = "",
        runtime_distill_dir_space: str = "",
    ) -> None:
        emitter_train = Path(self.cfg_xml_file).name if self.cfg_xml_file else ""
        emitter_runtime = Path(str(runtime_emitter_path or "")).name
        if emitter_train and emitter_runtime and (emitter_train != emitter_runtime):
            print(
                "[ImportanceSampling][ConfigMismatch] runtime emitter differs from IS training xml_file: "
                f"runtime='{emitter_runtime}', trained='{emitter_train}'."
            )

        distill_train = Path(self.cfg_distill_ckpt).name if self.cfg_distill_ckpt else ""
        distill_runtime = Path(str(runtime_distilled_ckpt_path or "")).name
        if distill_train and distill_runtime and (distill_train != distill_runtime):
            print(
                "[ImportanceSampling][ConfigMismatch] runtime distilled checkpoint differs from IS training distill_ckpt: "
                f"runtime='{distill_runtime}', trained='{distill_train}'."
            )

        coords_train = str(self.cfg_distill_coords_dir or "").strip().lower()
        coords_runtime = str(runtime_distill_coords_dir or "").strip().lower()
        if coords_train and coords_runtime and (coords_train != coords_runtime):
            print(
                "[ImportanceSampling][ConfigMismatch] runtime distilled coords_dir differs from IS training distill_coords_dir: "
                f"runtime='{coords_runtime}', trained='{coords_train}'."
            )

        dir_space_train = str(self.cfg_distill_dir_space or "").strip().lower()
        dir_space_runtime = str(runtime_distill_dir_space or "").strip().lower()
        if dir_space_train and dir_space_runtime and (dir_space_train != dir_space_runtime):
            print(
                "[ImportanceSampling][ConfigMismatch] runtime distilled dir_space differs from IS training distill_dir_space: "
                f"runtime='{dir_space_runtime}', trained='{dir_space_train}'."
            )

        if self.cfg_max_distance_multiplier is not None:
            try:
                cfg_ratio = float(self.cfg_max_distance_multiplier)
                if abs(cfg_ratio - float(runtime_max_distance_ratio)) > 1e-5:
                    print(
                        "[ImportanceSampling][ConfigMismatch] runtime max_distance_ratio differs from training max_distance_multiplier: "
                        f"runtime={float(runtime_max_distance_ratio):.6g}, trained={cfg_ratio:.6g}."
                    )
            except Exception:
                pass

        if self.cfg_sphere_radius is not None:
            try:
                cfg_radius = float(self.cfg_sphere_radius)
                print(
                    "[ImportanceSampling] radius check: runtime_emitter_radius={:.6g}, trained_sphere_radius={:.6g}".format(
                        float(runtime_emitter_radius),
                        cfg_radius,
                    )
                )
            except Exception:
                pass

    @staticmethod
    def _resolve_cfg_path(ckpt_path: str) -> str:
        ckpt = Path(ckpt_path).resolve()
        cfg_path = ckpt.parent.parent / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Could not auto-resolve importance-sampling config from checkpoint path. "
                f"Expected: {cfg_path}"
            )
        return str(cfg_path)

    @staticmethod
    def _normalize_representation(value) -> str:
        key = str(value or "nf").strip().lower()
        if key in {"nf", "flow", "normalizing_flow"}:
            return "nf"
        if key in {"discrete_grid", "discrete", "grid"}:
            return "discrete_grid"
        raise ValueError(
            f"Unsupported importance_sampling_representation '{value}'. "
            "Expected one of {'nf', 'discrete_grid'}."
        )

    @staticmethod
    def _normalize_ckpt_state(value) -> str:
        key = str(value or "auto").strip().lower()
        if key in {"", "default"}:
            key = "auto"
        if key not in {"auto", "model", "raw", "ema"}:
            raise ValueError(
                f"Unsupported importance-sampling checkpoint state '{value}'. "
                "Expected one of {'auto', 'model', 'raw', 'ema'}."
            )
        return key

    @staticmethod
    def _looks_like_state_dict(value) -> bool:
        if not isinstance(value, dict) or not value:
            return False
        has_tensor = False
        for key, tensor in value.items():
            if not isinstance(key, str):
                return False
            if torch.is_tensor(tensor):
                has_tensor = True
                continue
            # PyTorch state_dict values are tensors in this codebase. Reject
            # nested training checkpoints such as optimizer/scheduler payloads.
            return False
        return has_tensor

    @classmethod
    def _select_checkpoint_state_dict(
        cls,
        ckpt,
        *,
        requested_state: str,
        ckpt_path: str,
    ) -> tuple[dict, str]:
        requested = cls._normalize_ckpt_state(requested_state)
        if not isinstance(ckpt, dict):
            if cls._looks_like_state_dict(ckpt):
                return ckpt, "raw_checkpoint"
            raise ValueError(f"Unsupported importance-sampling checkpoint format at {ckpt_path}; expected dict.")

        meta = ckpt.get("meta", {})
        meta = meta if isinstance(meta, dict) else {}

        candidates: dict[str, object] = {
            "model": ckpt.get("model_state_dict", None),
            "state": ckpt.get("state_dict", None),
            "raw": ckpt.get("raw_model_state_dict", None),
            "ema": ckpt.get("ema_model_state_dict", None),
            "ema_state": ckpt.get("ema_state_dict", None),
        }

        def first_valid(names: tuple[str, ...]) -> tuple[dict, str] | None:
            for name in names:
                value = candidates.get(name, None)
                if cls._looks_like_state_dict(value):
                    return value, name
            return None

        if requested == "model":
            selected = first_valid(("model", "state"))
            if selected is None:
                raise KeyError(
                    f"Importance-sampling checkpoint {ckpt_path} is missing a valid model_state_dict/state_dict."
                )
            return selected

        if requested == "raw":
            selected = first_valid(("raw", "model", "state"))
            if selected is None:
                raise KeyError(
                    f"Importance-sampling checkpoint {ckpt_path} is missing a valid raw_model_state_dict."
                )
            return selected

        if requested == "ema":
            selected = first_valid(("ema", "ema_state", "model", "state"))
            if selected is None:
                raise KeyError(
                    f"Importance-sampling checkpoint {ckpt_path} is missing a valid ema_model_state_dict/ema_state_dict."
                )
            return selected

        selected = first_valid(("model", "state"))
        if selected is not None:
            source = selected[1]
            if bool(meta.get("save_raw_and_ema_checkpoint", False)):
                source += f"({str(meta.get('model_state_source', 'unknown'))})"
            return selected[0], source

        model_state_source = str(meta.get("model_state_source", "") or "").strip().lower()
        if model_state_source == "ema":
            selected = first_valid(("ema", "ema_state", "raw"))
        elif model_state_source == "raw":
            selected = first_valid(("raw", "ema", "ema_state"))
        else:
            selected = first_valid(("ema", "ema_state", "raw"))
        if selected is not None:
            return selected

        if cls._looks_like_state_dict(ckpt):
            return ckpt, "checkpoint"
        raise KeyError(
            f"Importance-sampling checkpoint {ckpt_path} does not contain a valid model state dict. "
            "Expected model_state_dict/state_dict, or raw_model_state_dict/ema_model_state_dict "
            "for save_raw_and_ema_checkpoint=True checkpoints."
        )

    def _is_discrete_grid(self) -> bool:
        return self.importance_sampling_representation == "discrete_grid"

    def is_rgb_discrete_model(self) -> bool:
        return self._is_discrete_grid() and self.channel_conditioning

    def _prepare_center(self, center: torch.Tensor, *, n: int, dtype: torch.dtype) -> torch.Tensor:
        center_t = center.to(device=self.device, dtype=dtype)
        if center_t.ndim == 1:
            center_t = center_t.unsqueeze(0)
        if center_t.shape[0] == 1:
            center_t = center_t.expand(n, -1)
        elif center_t.shape[0] != n:
            raise ValueError(f"Center batch mismatch: got {center_t.shape[0]} entries for n={n}.")
        return center_t

    def _prepare_scalar_param(self, value, *, n: int, dtype: torch.dtype, name: str) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            out = value.to(device=self.device, dtype=dtype)
            if out.ndim == 0:
                out = out.unsqueeze(0)
            out = out.reshape(-1)
            if out.shape[0] == 1:
                out = out.expand(n)
            elif out.shape[0] != n:
                raise ValueError(f"{name} batch mismatch: got {out.shape[0]} entries for n={n}.")
            return out
        return torch.full((n,), float(value), device=self.device, dtype=dtype)

    def _build_condition(
        self,
        point: torch.Tensor,
        center: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        max_distance: float | torch.Tensor,
        enforce_max_distance: bool = True,
    ) -> torch.Tensor:
        return build_sphcap_condition(
            point,
            center,
            max_distance=max_distance,
            include_theta_c=self.include_theta_c,
            theta_c=theta_c,
            enforce_max_distance=enforce_max_distance,
        )

    def _model_log_prob_tiled(self, uv01: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        tile_size = self.is_max_batch if self.is_max_batch > 0 else self.max_batch
        if hasattr(self.model, "log_prob"):
            out = _log_prob_tiled(self.model, uv01, condition, tile_size)
            return out.reshape(-1)

        n = int(uv01.shape[0])
        tile = tile_size if tile_size > 0 else n
        chunks = []
        for start in range(0, n, tile):
            end = min(n, start + tile)
            with torch.no_grad():
                chunks.append(self.model(uv01[start:end], c=condition[start:end]).reshape(-1))
        return torch.cat(chunks, dim=0)

    def _sample_uv_and_log_prob(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(condition.shape[0])
        if n == 0:
            empty = torch.zeros((0, 2), device=self.device, dtype=torch.float32)
            return empty, torch.zeros((0,), device=self.device, dtype=torch.float32)

        uv01 = None
        log_prob = None
        tile = self.is_max_batch if self.is_max_batch > 0 else n

        if hasattr(self.model, "sample_logprob"):
            if n <= tile:
                try:
                    uv01, log_prob = self.model.sample_logprob(n, c=condition, device=self.device)
                except TypeError:
                    uv01, log_prob = self.model.sample_logprob(n, c=condition)
                uv01 = uv01.reshape(n, 2)
                log_prob = log_prob.reshape(n)
            else:
                uv_chunks = []
                lp_chunks = []
                for start in range(0, n, tile):
                    end = min(n, start + tile)
                    m = end - start
                    cond_chunk = condition[start:end]
                    try:
                        uv_chunk, lp_chunk = self.model.sample_logprob(m, c=cond_chunk, device=self.device)
                    except TypeError:
                        uv_chunk, lp_chunk = self.model.sample_logprob(m, c=cond_chunk)
                    uv_chunks.append(uv_chunk.reshape(m, 2))
                    lp_chunks.append(lp_chunk.reshape(m))
                uv01 = torch.cat(uv_chunks, dim=0)
                log_prob = torch.cat(lp_chunks, dim=0)
        else:
            if not hasattr(self.model, "sample"):
                raise RuntimeError("Importance-sampling model does not expose sample/sample_logprob.")
            try:
                uv01 = self.model.sample(n, c=condition, device=self.device)
            except TypeError:
                uv01 = self.model.sample(n, c=condition)
            uv01 = uv01.reshape(n, 2)
            log_prob = None

        # Always recompute log_prob via the forward-density path to keep
        # sample_dirs_and_pdf() and pdf_dirs() numerically consistent.
        uv01 = torch.clamp(uv01, 1e-6, 1.0 - 1e-6)
        log_prob = self._model_log_prob_tiled(uv01, condition)
        return uv01, log_prob

    def _predict_discrete_log_map_tiled(self, condition: torch.Tensor) -> torch.Tensor:
        n = int(condition.shape[0])
        if n == 0:
            h = max(int(self.discrete_grid_resolution), 1)
            c = max(int(self.discrete_map_channels), 1)
            return torch.zeros((0, c, h, h), device=self.device, dtype=torch.float32)

        tile = self.is_max_batch if self.is_max_batch > 0 else n
        chunks = []
        for start in range(0, n, tile):
            end = min(n, start + tile)
            cond_chunk = condition[start:end]
            if self._model_is_torch:
                with torch.no_grad():
                    if hasattr(self.model, "predict_log_map"):
                        out = self.model.predict_log_map(cond_chunk)
                    else:
                        try:
                            out = self.model(c=cond_chunk)
                        except TypeError:
                            out = self.model(condition=cond_chunk)
                out = out.float()
            else:
                cond_chunk_dr = _torch_to_tensorxf(cond_chunk)
                if hasattr(self.model, "predict_log_map"):
                    out = _tensorxf_to_torch(self.model.predict_log_map(cond_chunk_dr), device=self.device)
                else:
                    raise RuntimeError(
                        "Non-torch discrete-grid importance sampling requires predict_log_map()."
                    )
                if out.ndim == 2:
                    h = max(int(self.discrete_grid_resolution), 1)
                    c = max(int(self.discrete_map_channels), 1)
                    out = out.reshape(end - start, c, h, h)
            if out.ndim == 3:
                out = out.unsqueeze(1)
            if out.ndim != 4:
                raise RuntimeError(
                    f"Discrete-grid model output must have shape (N,C,H,W), got {tuple(out.shape)}."
                )
            chunks.append(out)
        return torch.cat(chunks, dim=0)

    def _predict_discrete_linear_map_tiled(self, condition: torch.Tensor) -> torch.Tensor:
        n = int(condition.shape[0])
        if n == 0:
            h = max(int(self.discrete_grid_resolution), 1)
            c = max(int(self.discrete_map_channels), 1)
            return torch.zeros((0, c, h, h), device=self.device, dtype=torch.float32)

        tile = self.is_max_batch if self.is_max_batch > 0 else n
        chunks = []
        for start in range(0, n, tile):
            end = min(n, start + tile)
            cond_chunk = condition[start:end]
            if self._model_is_torch:
                with torch.no_grad():
                    if hasattr(self.model, "predict_linear_map"):
                        out = self.model.predict_linear_map(cond_chunk)
                    elif hasattr(self.model, "predict_log_map"):
                        out = self.model.predict_log_map(cond_chunk)
                        out = torch.expm1(out.float()).clamp(min=0.0)
                    else:
                        try:
                            out = self.model(c=cond_chunk)
                        except TypeError:
                            out = self.model(condition=cond_chunk)
                        out = torch.expm1(out.float()).clamp(min=0.0)
                out = out.float()
            else:
                cond_chunk_dr = _torch_to_tensorxf(cond_chunk)
                if hasattr(self.model, "predict_linear_map"):
                    out = _tensorxf_to_torch(self.model.predict_linear_map(cond_chunk_dr), device=self.device)
                elif hasattr(self.model, "predict_log_map"):
                    out = _tensorxf_to_torch(self.model.predict_log_map(cond_chunk_dr), device=self.device)
                    out = torch.expm1(out).clamp(min=0.0)
                else:
                    raise RuntimeError(
                        "Non-torch discrete-grid importance sampling requires predict_linear_map() "
                        "or predict_log_map()."
                    )
                if out.ndim == 2:
                    h = max(int(self.discrete_grid_resolution), 1)
                    c = max(int(self.discrete_map_channels), 1)
                    out = out.reshape(end - start, c, h, h)
            if out.ndim == 3:
                out = out.unsqueeze(1)
            if out.ndim != 4:
                raise RuntimeError(
                    f"Discrete-grid linear model output must have shape (N,C,H,W), got {tuple(out.shape)}."
                )
            chunks.append(out)
        return torch.cat(chunks, dim=0)

    def _build_rgb_channel_condition(self, base_condition: torch.Tensor) -> torch.Tensor:
        n = int(base_condition.shape[0])
        if n == 0:
            return torch.zeros((0, self.condition_dim + 1), device=self.device, dtype=torch.float32)
        base = base_condition.to(device=self.device, dtype=torch.float32)
        channel_ids = torch.arange(3, device=self.device, dtype=base.dtype).view(1, 3, 1).expand(n, -1, -1)
        base_rep = base[:, None, :].expand(-1, 3, -1)
        return torch.cat([base_rep, channel_ids], dim=-1).reshape(n * 3, self.condition_dim + 1)

    def _predict_discrete_rgb_linear_map_tiled(self, base_condition: torch.Tensor) -> torch.Tensor:
        if not self.is_rgb_discrete_model():
            raise RuntimeError("RGB discrete-map prediction requested for a non-RGB discrete checkpoint.")
        if not self._model_is_torch:
            n = int(base_condition.shape[0])
            if n == 0:
                h = max(int(self.discrete_grid_resolution), 1)
                return torch.zeros((0, 3, h, h), device=self.device, dtype=torch.float32)
            tile = self.is_max_batch if self.is_max_batch > 0 else n
            chunks = []
            for start in range(0, n, tile):
                end = min(n, start + tile)
                base_chunk = base_condition[start:end].to(device=self.device, dtype=torch.float32)
                base_chunk_dr = _torch_to_tensorxf(base_chunk)
                if hasattr(self.model, "predict_log_rgb_maps"):
                    out = _tensorxf_to_torch(self.model.predict_log_rgb_maps(base_chunk_dr), device=self.device)
                    out = torch.expm1(out).clamp(min=0.0)
                    h = int(self.discrete_grid_resolution)
                    w = h
                    out = out.reshape(end - start, 3, h, w)
                else:
                    channel_chunks = []
                    for channel_idx in range(3):
                        cond_ch = torch.cat(
                            [
                                base_chunk,
                                torch.full(
                                    (end - start, 1),
                                    float(channel_idx),
                                    device=self.device,
                                    dtype=base_chunk.dtype,
                                ),
                            ],
                            dim=-1,
                        )
                        linear_ch = self._predict_discrete_linear_map_tiled(cond_ch)
                        if linear_ch.ndim != 4 or int(linear_ch.shape[1]) != 1:
                            raise RuntimeError(
                                "Color discrete importance sampling expects per-channel output shape "
                                f"(N,1,H,W), got {tuple(linear_ch.shape)}."
                            )
                        channel_chunks.append(linear_ch[:, 0])
                    out = torch.stack(channel_chunks, dim=1)
                chunks.append(out.float())
            return torch.cat(chunks, dim=0)

        rgb_condition = self._build_rgb_channel_condition(base_condition)
        linear = self._predict_discrete_linear_map_tiled(rgb_condition)
        if linear.ndim != 4 or int(linear.shape[1]) != 1:
            raise RuntimeError(
                "Color discrete importance sampling expects per-channel model output shape (N,1,H,W), "
                f"got {tuple(linear.shape)}."
            )
        n = int(base_condition.shape[0])
        h = int(linear.shape[2])
        w = int(linear.shape[3])
        if int(linear.shape[0]) != (n * 3):
            raise RuntimeError(
                "Color discrete importance sampling expected {exp} channel-conditioned outputs, got {got}.".format(
                    exp=n * 3,
                    got=int(linear.shape[0]),
                )
            )
        return linear.reshape(n, 3, 1, h, w)[:, :, 0]

    @staticmethod
    def _map_luminance(rgb: torch.Tensor) -> torch.Tensor:
        return (rgb[:, 0] * 0.2126) + (rgb[:, 1] * 0.7152) + (rgb[:, 2] * 0.0722)

    def _discrete_mass_table(self, logits_map: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        logits_map = torch.nan_to_num(logits_map, nan=0.0, posinf=0.0, neginf=0.0)
        if logits_map.ndim != 4:
            raise RuntimeError(f"Expected discrete logits map with 4 dims, got {tuple(logits_map.shape)}.")
        n, c, h, w = logits_map.shape
        if c != 1:
            raise RuntimeError(
                "Discrete-grid logits+softmax importance sampling expects map_channels=1."
            )
        flat_logits = logits_map[:, 0].reshape(n, -1)
        log_mass = F.log_softmax(flat_logits, dim=1)
        return log_mass.exp(), h, w

    def _cell_center_uv01_grid(self, h: int, w: int, *, dtype: torch.dtype) -> torch.Tensor:
        u = (torch.arange(w, device=self.device, dtype=dtype) + 0.5) / float(w)
        v = (torch.arange(h, device=self.device, dtype=dtype) + 0.5) / float(h)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        return torch.stack([uu, vv], dim=-1).reshape(-1, 2)

    @staticmethod
    def _bilinear_patch_axis(
        length: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if int(length) <= 0:
            raise ValueError(f"Bilinear patch axis length must be > 0, got {length}.")
        idx0 = torch.cat(
            [
                torch.zeros((1,), device=device, dtype=torch.long),
                torch.arange(max(int(length) - 1, 0), device=device, dtype=torch.long),
                torch.full((1,), max(int(length) - 1, 0), device=device, dtype=torch.long),
            ],
            dim=0,
        )
        idx1 = torch.cat(
            [
                torch.zeros((1,), device=device, dtype=torch.long),
                torch.arange(1, int(length), device=device, dtype=torch.long),
                torch.full((1,), max(int(length) - 1, 0), device=device, dtype=torch.long),
            ],
            dim=0,
        )
        start = torch.cat(
            [
                torch.tensor([-0.5], device=device, dtype=dtype),
                torch.arange(max(int(length) - 1, 0), device=device, dtype=dtype),
                torch.tensor([max(int(length) - 1, 0)], device=device, dtype=dtype),
            ],
            dim=0,
        )
        width = torch.cat(
            [
                torch.tensor([0.5], device=device, dtype=dtype),
                torch.ones((max(int(length) - 1, 0),), device=device, dtype=dtype),
                torch.tensor([0.5], device=device, dtype=dtype),
            ],
            dim=0,
        )
        return idx0, idx1, start, width

    @staticmethod
    def _invert_linear_cdf(
        coeff0: torch.Tensor,
        coeff1: torch.Tensor,
        unit_sample: torch.Tensor,
    ) -> torch.Tensor:
        norm = (coeff0 + (0.5 * coeff1)).clamp(min=1e-12)
        linear_mask = torch.abs(coeff1) < 1e-8
        quad_disc = torch.clamp((coeff0 * coeff0) + (2.0 * coeff1 * unit_sample * norm), min=0.0)
        quad_root = (-coeff0 + torch.sqrt(quad_disc)) / torch.where(
            linear_mask,
            torch.ones_like(coeff1),
            coeff1,
        )
        linear_root = unit_sample
        return torch.where(linear_mask, linear_root, quad_root).clamp(0.0, 1.0)

    @staticmethod
    def _lookup_bilinear_grid_uv(uv01: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        if grid.ndim not in {3, 4}:
            raise RuntimeError(f"Expected grid with shape (N,H,W) or (N,C,H,W), got {tuple(grid.shape)}.")
        has_channel = (grid.ndim == 4)
        grid_f = grid.float()
        if not has_channel:
            grid_f = grid_f.unsqueeze(1)

        n, c, h, w = grid_f.shape
        if int(uv01.shape[0]) != n:
            raise ValueError(f"UV batch mismatch: got {uv01.shape[0]} entries for grid batch {n}.")

        u = torch.clamp(uv01[:, 0], 0.0, 1.0 - 1e-6)
        v = torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-6)
        x = torch.clamp((u * float(w)) - 0.5, 0.0, float(max(w - 1, 0)))
        y = torch.clamp((v * float(h)) - 0.5, 0.0, float(max(h - 1, 0)))

        x0 = torch.floor(x).long()
        y0 = torch.floor(y).long()
        x1 = torch.clamp(x0 + 1, max=max(w - 1, 0))
        y1 = torch.clamp(y0 + 1, max=max(h - 1, 0))

        wx1 = (x - x0.float()).view(n, 1)
        wy1 = (y - y0.float()).view(n, 1)
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1

        batch_idx = torch.arange(n, device=uv01.device)
        v00 = grid_f[batch_idx, :, y0, x0]
        v10 = grid_f[batch_idx, :, y0, x1]
        v01 = grid_f[batch_idx, :, y1, x0]
        v11 = grid_f[batch_idx, :, y1, x1]
        out = (
            (v00 * (wx0 * wy0))
            + (v10 * (wx1 * wy0))
            + (v01 * (wx0 * wy1))
            + (v11 * (wx1 * wy1))
        )
        return out[:, 0] if not has_channel else out

    def _discrete_rgb_density_grid(
        self,
        rgb_map: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        radius: float,
    ) -> torch.Tensor:
        rgb_map = torch.nan_to_num(rgb_map.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        if rgb_map.ndim != 4 or int(rgb_map.shape[1]) != 3:
            raise RuntimeError(
                f"Expected RGB discrete map with shape (N,3,H,W), got {tuple(rgb_map.shape)}."
            )
        n, _c, h, w = rgb_map.shape
        lum_grid = self._map_luminance(rgb_map.permute(0, 2, 3, 1).reshape(-1, 3)).reshape(n, h, w)
        if self.discrete_color_target_space == "pure_radiance_uv_grid":
            uv_centers = self._cell_center_uv01_grid(h, w, dtype=rgb_map.dtype)
            uv_rep = uv_centers.unsqueeze(0).expand(n, -1, -1).reshape(n * h * w, 2)
            theta_rep = theta_c[:, None].expand(-1, h * w).reshape(-1)
            jac = self._uv_jacobian(
                uv_rep,
                theta_rep,
                radius=radius,
            ).reshape(n, h, w)
            lum_grid = lum_grid * jac
        return lum_grid

    def _sphcap_cell_mean_jacobian_grid(
        self,
        theta_c: torch.Tensor,
        *,
        h: int,
        w: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if int(h) <= 0 or int(w) <= 0:
            raise ValueError(f"Invalid grid shape h={h}, w={w}.")
        theta_t = theta_c.to(device=self.device, dtype=dtype).reshape(-1)
        col = torch.arange(int(w), device=self.device, dtype=dtype).view(1, 1, int(w))
        if self.cap_parameterization in ("equal_area_square", "disk_concentric"):
            mean_jac_col = (2.0 * torch.pi) * (1.0 - torch.cos(theta_t)).view(-1, 1, 1)
            mean_jac = mean_jac_col.expand(-1, int(h), int(w))
        else:
            theta0 = theta_t.view(-1, 1, 1) * (col / float(w))
            theta1 = theta_t.view(-1, 1, 1) * ((col + 1.0) / float(w))
            mean_jac_col = (2.0 * torch.pi * float(w)) * (torch.cos(theta0) - torch.cos(theta1))
            mean_jac = mean_jac_col.expand(-1, int(h), int(w))
        return torch.nan_to_num(mean_jac, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)

    def _discrete_rgb_biased_cell_mass_grid(
        self,
        rgb_map: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        radius: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        valid_combos = {
            ("sphcap", "pure_radiance_uv_grid"),
            ("perspective", "pure_radiance_perspective_square_grid"),
        }
        if (self.proposal_domain, self.discrete_color_target_space) not in valid_combos:
            raise ValueError(
                "Biased RGB discrete IS supports (proposal_domain, target_space) in "
                f"{valid_combos}; got ({self.proposal_domain!r}, "
                f"{self.discrete_color_target_space!r})."
            )
        rgb_map = torch.nan_to_num(rgb_map.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        if rgb_map.ndim != 4 or int(rgb_map.shape[1]) != 3:
            raise RuntimeError(
                f"Expected RGB discrete map with shape (N,3,H,W), got {tuple(rgb_map.shape)}."
            )
        n, _c, h, w = rgb_map.shape
        lum_grid = self._map_luminance(rgb_map.permute(0, 2, 3, 1).reshape(-1, 3)).reshape(n, h, w)
        if self.proposal_domain == "sphcap":
            mean_jac = self._sphcap_cell_mean_jacobian_grid(theta_c, h=h, w=w, dtype=rgb_map.dtype)
        else:  # perspective
            uv_centers = self._cell_center_uv01_grid(h, w, dtype=rgb_map.dtype)
            uv_rep = uv_centers.unsqueeze(0).expand(n, -1, -1).reshape(n * h * w, 2)
            theta_rep = theta_c[:, None].expand(-1, h * w).reshape(-1)
            if torch.is_tensor(radius):
                radius_rep = radius.reshape(-1, 1).expand(-1, h * w).reshape(-1)
            else:
                radius_rep = radius
            mean_jac = self._uv_jacobian(uv_rep, theta_rep, radius=radius_rep).reshape(n, h, w)
        mass = lum_grid * mean_jac
        return torch.nan_to_num(mass, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)

    @staticmethod
    def _validate_rgb_mass_grid_pair(
        mass_grid: torch.Tensor,
        rgb_map: torch.Tensor,
    ) -> tuple[int, int, int]:
        if mass_grid.ndim != 3:
            raise RuntimeError(f"Expected mass_grid shape (N,H,W), got {tuple(mass_grid.shape)}.")
        if rgb_map.ndim != 4 or int(rgb_map.shape[1]) != 3:
            raise RuntimeError(f"Expected rgb_map shape (N,3,H,W), got {tuple(rgb_map.shape)}.")
        n, h, w = mass_grid.shape
        if tuple(rgb_map.shape) != (n, 3, h, w):
            raise RuntimeError(
                "mass_grid/rgb_map shape mismatch: "
                f"mass_grid={tuple(mass_grid.shape)}, rgb_map={tuple(rgb_map.shape)}."
            )
        return int(n), int(h), int(w)

    @torch.no_grad()
    def sample_rgb_biased_dirs_pdf_radiance_from_mass_grid(
        self,
        point: torch.Tensor,
        *,
        center: torch.Tensor,
        radius: float | torch.Tensor,
        mass_grid: torch.Tensor,
        rgb_map: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        max_distance: float | torch.Tensor | None = None,
        interpolation: str = "piecewise",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if interpolation not in {"piecewise", "bilinear"}:
            raise ValueError(
                f"Unsupported interpolation '{interpolation}'. Expected 'piecewise' or 'bilinear'."
            )
        n = int(point.shape[0])
        if n == 0:
            empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
            empty_rgb = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            return empty_vec, empty_pdf, empty_rgb

        point_t = point.to(device=self.device, dtype=torch.float32)
        center_t = self._prepare_center(center, n=n, dtype=point_t.dtype)
        radius_t = self._prepare_scalar_param(radius, n=n, dtype=point_t.dtype, name="radius")
        mass_grid = torch.nan_to_num(
            mass_grid.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        rgb_map = torch.nan_to_num(
            rgb_map.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        grid_n, h, w = self._validate_rgb_mass_grid_pair(mass_grid, rgb_map)
        if grid_n != n:
            raise ValueError(f"point/mass_grid batch mismatch: point={n}, mass_grid={grid_n}.")

        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
            if int(active_mask_t.shape[0]) != n:
                raise ValueError(
                    "active_mask length mismatch in sample_rgb_biased_dirs_pdf_radiance_from_mass_grid: "
                    f"got {active_mask_t.shape[0]}, expected {n}."
                )

        dist = torch.norm(point_t - center_t, dim=-1)
        finite_mask = torch.isfinite(point_t).all(dim=-1) & torch.isfinite(dist)
        if max_distance is not None:
            max_dist_t = self._prepare_scalar_param(max_distance, n=n, dtype=point_t.dtype, name="max_distance")
            tol_t = torch.maximum(torch.full((n,), 1e-6, device=self.device, dtype=point_t.dtype), 1e-5 * max_dist_t)
            finite_mask = finite_mask & (dist <= (max_dist_t + tol_t))
        valid_mask = active_mask_t & finite_mask

        dirs_world_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
        rgb_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        if not bool(torch.any(valid_mask)):
            return dirs_world_full, q_dir_full, rgb_full

        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        point_v = point_t[valid_idx]
        center_v = center_t[valid_idx]
        radius_v = radius_t[valid_idx]
        theta_c = theta_c_from_point(point_v, center_v, radius_v)
        axis = center_v - point_v
        mass_v = mass_grid[valid_idx]
        rgb_v = rgb_map[valid_idx]
        total_mass = mass_v.reshape(int(valid_idx.shape[0]), -1).sum(dim=1)
        density_valid = torch.isfinite(total_mass) & (total_mass > 1e-20)

        dirs_valid = torch.zeros((int(valid_idx.shape[0]), 3), device=self.device, dtype=point_v.dtype)
        q_valid = torch.zeros((int(valid_idx.shape[0]),), device=self.device, dtype=point_v.dtype)
        rgb_valid = torch.zeros((int(valid_idx.shape[0]), 3), device=self.device, dtype=point_v.dtype)
        if bool(torch.any(density_valid)):
            idx_density = torch.nonzero(density_valid, as_tuple=False).squeeze(1)
            if interpolation == "bilinear":
                mass_density = mass_v[idx_density]
                uv01, p_uv_density, _bilinear_ok = self._sample_exact_bilinear_uv(mass_density)
                dirs_density, jac_density = self._uv_to_dir_and_jacobian(
                    uv01,
                    axis[idx_density],
                    theta_c[idx_density],
                    radius=float(radius),
                )
                rgb_density = self._lookup_bilinear_grid_uv(uv01, rgb_v[idx_density])
                q_density = p_uv_density / jac_density.clamp(min=1e-12)
                q_density = torch.nan_to_num(q_density, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            else:
                selected_idx, uv01, selected_mass = self._sample_discrete_uv_from_mass(
                    mass_v[idx_density].reshape(int(idx_density.shape[0]), h * w),
                    h=h,
                    w=w,
                    dtype=point_v.dtype,
                )
                dirs_density, jac_density = self._uv_to_dir_and_jacobian(
                    uv01,
                    axis[idx_density],
                    theta_c[idx_density],
                    radius=float(radius),
                )
                rgb_cells = rgb_v[idx_density].permute(0, 2, 3, 1).reshape(int(idx_density.shape[0]), h * w, 3)
                rgb_density = self._lookup_rgb_for_flat_idx(rgb_cells, selected_idx)
                p_cell = selected_mass / total_mass[idx_density].clamp(min=1e-12)
                p_uv = p_cell * float(h * w)
                q_density = p_uv / jac_density.clamp(min=1e-12)
                q_density = torch.nan_to_num(q_density, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            dirs_valid[idx_density] = dirs_density
            q_valid[idx_density] = q_density
            rgb_valid[idx_density] = rgb_density

        if bool(torch.any(~density_valid)):
            idx_uniform = torch.nonzero(~density_valid, as_tuple=False).squeeze(1)
            dirs_uniform, q_uniform = self._sample_uniform_cap_from_theta_c(
                axis[idx_uniform],
                theta_c[idx_uniform],
                dtype=point_v.dtype,
            )
            dirs_valid[idx_uniform] = dirs_uniform
            q_valid[idx_uniform] = q_uniform

        dirs_world_full[valid_idx] = dirs_valid
        q_dir_full[valid_idx] = q_valid
        rgb_full[valid_idx] = rgb_valid

        return dirs_world_full, q_dir_full, rgb_full

    @torch.no_grad()
    def pdf_and_cellrgb_biased_for_dir_from_mass_grid(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        center: torch.Tensor,
        radius: float | torch.Tensor,
        mass_grid: torch.Tensor,
        rgb_map: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        max_distance: float | torch.Tensor | None = None,
        interpolation: str = "piecewise",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if interpolation not in {"piecewise", "bilinear"}:
            raise ValueError(
                f"Unsupported interpolation '{interpolation}'. Expected 'piecewise' or 'bilinear'."
            )
        n = int(point.shape[0])
        q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
        rgb_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        if n == 0:
            return q_dir_full, rgb_full

        point_t = point.to(device=self.device, dtype=torch.float32)
        dirs_t = dirs_world.to(device=self.device, dtype=torch.float32)
        center_t = self._prepare_center(center, n=n, dtype=point_t.dtype)
        radius_t = self._prepare_scalar_param(radius, n=n, dtype=point_t.dtype, name="radius")
        mass_grid = torch.nan_to_num(
            mass_grid.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        rgb_map = torch.nan_to_num(
            rgb_map.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        grid_n, h, w = self._validate_rgb_mass_grid_pair(mass_grid, rgb_map)
        if grid_n != n:
            raise ValueError(f"point/mass_grid batch mismatch: point={n}, mass_grid={grid_n}.")

        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
            if int(active_mask_t.shape[0]) != n:
                raise ValueError(
                    "active_mask length mismatch in pdf_and_cellrgb_biased_for_dir_from_mass_grid: "
                    f"got {active_mask_t.shape[0]}, expected {n}."
                )

        dist = torch.norm(point_t - center_t, dim=-1)
        finite_mask = (
            torch.isfinite(point_t).all(dim=-1)
            & torch.isfinite(dirs_t).all(dim=-1)
            & torch.isfinite(dist)
        )
        if max_distance is not None:
            max_dist_t = self._prepare_scalar_param(max_distance, n=n, dtype=point_t.dtype, name="max_distance")
            tol_t = torch.maximum(torch.full((n,), 1e-6, device=self.device, dtype=point_t.dtype), 1e-5 * max_dist_t)
            finite_mask = finite_mask & (dist <= (max_dist_t + tol_t))
        dir_norm_ok = torch.norm(dirs_t, dim=-1) > 1e-12
        valid_mask = active_mask_t & finite_mask & dir_norm_ok
        if not bool(torch.any(valid_mask)):
            return q_dir_full, rgb_full

        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        point_v = point_t[valid_idx]
        dirs_v = dirs_t[valid_idx]
        center_v = center_t[valid_idx]
        radius_v = radius_t[valid_idx]
        theta_c = theta_c_from_point(point_v, center_v, radius_v)
        axis = center_v - point_v
        uv01, inside_cap = self._dir_to_uv_and_inside(
            dirs_v,
            axis,
            theta_c,
            radius=radius_v,
        )
        uv01_eval = torch.stack(
            [
                torch.clamp(uv01[:, 0], 0.0, 1.0 - 1e-7),
                torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-7),
            ],
            dim=-1,
        )
        mass_v = mass_grid[valid_idx]
        rgb_v = rgb_map[valid_idx]
        jac = self._uv_jacobian(
            uv01_eval,
            theta_c,
            radius=radius_v,
        )
        if interpolation == "bilinear":
            dist_info = self._exact_bilinear_distribution_from_grid(mass_v)
            total_mass = dist_info["total_mass"]
            mass_uv = self._lookup_bilinear_grid_uv(uv01_eval, mass_v)
            p_uv = torch.where(
                total_mass > 0.0,
                mass_uv / total_mass.clamp(min=1e-12),
                torch.zeros_like(mass_uv),
            )
            selected_rgb = self._lookup_bilinear_grid_uv(uv01_eval, rgb_v)
        else:
            col = torch.clamp((uv01_eval[:, 0] * float(w)).long(), 0, w - 1)
            row = torch.clamp((uv01_eval[:, 1] * float(h)).long(), 0, h - 1)
            target_cell = row * w + col
            mass_flat = mass_v.reshape(int(mass_v.shape[0]), h * w)
            total_mass = mass_flat.sum(dim=1)
            selected_mass = mass_flat.gather(1, target_cell.unsqueeze(1)).squeeze(1)
            rgb_cells = rgb_v.permute(0, 2, 3, 1).reshape(int(rgb_v.shape[0]), h * w, 3)
            selected_rgb = self._lookup_rgb_for_flat_idx(rgb_cells, target_cell)
            p_cell = selected_mass / total_mass.clamp(min=1e-12)
            p_uv = p_cell * float(h * w)
        q_dir = p_uv / jac.clamp(min=1e-12)
        has_mass = total_mass > 0.0
        q_dir = torch.where(inside_cap & has_mass, q_dir, torch.zeros_like(q_dir))
        q_dir = torch.nan_to_num(q_dir, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        selected_rgb = torch.where(
            (inside_cap & has_mass).unsqueeze(-1),
            selected_rgb,
            torch.zeros_like(selected_rgb),
        )
        q_dir_full[valid_idx] = q_dir
        rgb_full[valid_idx] = selected_rgb
        return q_dir_full, rgb_full

    def _exact_bilinear_distribution_from_grid(
        self,
        scalar_grid: torch.Tensor,
    ) -> dict[str, torch.Tensor | int]:
        if scalar_grid.ndim != 3:
            raise RuntimeError(f"Expected scalar grid with shape (N,H,W), got {tuple(scalar_grid.shape)}.")
        grid = torch.nan_to_num(scalar_grid.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        n, h, w = grid.shape
        ix0, ix1, x_start, x_width = self._bilinear_patch_axis(w, device=grid.device, dtype=grid.dtype)
        iy0, iy1, y_start, y_width = self._bilinear_patch_axis(h, device=grid.device, dtype=grid.dtype)

        row0 = grid.index_select(1, iy0)
        row1 = grid.index_select(1, iy1)
        q00 = row0.index_select(2, ix0)
        q10 = row0.index_select(2, ix1)
        q01 = row1.index_select(2, ix0)
        q11 = row1.index_select(2, ix1)

        a = q00
        b = q10 - q00
        c = q01 - q00
        d = q11 - q10 - q01 + q00
        patch_integral = (a + (0.5 * b) + (0.5 * c) + (0.25 * d)).clamp(min=0.0)
        area_scale = (y_width.view(1, -1, 1) * x_width.view(1, 1, -1)) / float(max(h * w, 1))
        patch_mass = patch_integral * area_scale
        total_mass = patch_mass.reshape(n, -1).sum(dim=1)
        return {
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "patch_mass": patch_mass,
            "total_mass": total_mass,
            "x_start": x_start,
            "x_width": x_width,
            "y_start": y_start,
            "y_width": y_width,
            "h": h,
            "w": w,
        }

    def _sample_exact_bilinear_uv(
        self,
        scalar_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._exact_bilinear_distribution_from_grid(scalar_grid)
        patch_mass = dist["patch_mass"].reshape(int(scalar_grid.shape[0]), -1)
        total_mass = dist["total_mass"]
        uv01 = torch.zeros((int(scalar_grid.shape[0]), 2), device=self.device, dtype=scalar_grid.dtype)
        p_uv = torch.zeros((int(scalar_grid.shape[0]),), device=self.device, dtype=scalar_grid.dtype)
        valid_mass = total_mass > 0.0
        if not bool(torch.any(valid_mass)):
            return uv01, p_uv, valid_mass

        valid_idx = torch.nonzero(valid_mass, as_tuple=False).squeeze(1)
        patch_mass_v = patch_mass[valid_idx]
        patch_prob_v = patch_mass_v / patch_mass_v.sum(dim=1, keepdim=True).clamp(min=1e-12)
        sampled_patch = torch.multinomial(patch_prob_v, num_samples=1, replacement=True).squeeze(1)

        wp = int(torch.numel(dist["x_start"]))
        py = torch.div(sampled_patch, wp, rounding_mode="floor")
        px = sampled_patch - (py * wp)

        flat_idx = sampled_patch.unsqueeze(1)
        a = dist["a"].reshape(int(scalar_grid.shape[0]), -1)[valid_idx].gather(1, flat_idx).squeeze(1)
        b = dist["b"].reshape(int(scalar_grid.shape[0]), -1)[valid_idx].gather(1, flat_idx).squeeze(1)
        c = dist["c"].reshape(int(scalar_grid.shape[0]), -1)[valid_idx].gather(1, flat_idx).squeeze(1)
        d = dist["d"].reshape(int(scalar_grid.shape[0]), -1)[valid_idx].gather(1, flat_idx).squeeze(1)

        u_t = torch.rand((int(valid_idx.shape[0]),), device=self.device, dtype=scalar_grid.dtype)
        v_t = torch.rand((int(valid_idx.shape[0]),), device=self.device, dtype=scalar_grid.dtype)
        coeff0_t = a + (0.5 * b)
        coeff1_t = c + (0.5 * d)
        t = self._invert_linear_cdf(coeff0_t, coeff1_t, v_t)

        coeff0_s = a + (c * t)
        coeff1_s = b + (d * t)
        s = self._invert_linear_cdf(coeff0_s, coeff1_s, u_t)

        x = dist["x_start"][px] + (dist["x_width"][px] * s)
        y = dist["y_start"][py] + (dist["y_width"][py] * t)
        uv_v = torch.stack(
            [
                (x + 0.5) / float(dist["w"]),
                (y + 0.5) / float(dist["h"]),
            ],
            dim=-1,
        ).clamp(1e-6, 1.0 - 1e-6)
        uv01[valid_idx] = uv_v
        p_uv[valid_idx] = self._lookup_bilinear_grid_uv(uv_v, scalar_grid[valid_idx]) / total_mass[valid_idx].clamp(min=1e-12)
        return uv01, p_uv, valid_mass

    @staticmethod
    def _lookup_mass_for_uv(uv01: torch.Tensor, mass: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        u = torch.clamp(uv01[:, 0], 0.0, 1.0 - 1e-6)
        v = torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-6)
        px = (u * float(w)).long().clamp(0, w - 1)
        py = (v * float(h)).long().clamp(0, h - 1)
        flat_idx = py * w + px
        mass_val = mass.gather(1, flat_idx.unsqueeze(1)).squeeze(1)
        return mass_val, flat_idx

    @staticmethod
    def _lookup_rgb_for_flat_idx(rgb_cells: torch.Tensor, flat_idx: torch.Tensor) -> torch.Tensor:
        # Defensive clamp at the actual gather site: torch.multinomial can
        # return an index equal to num_classes when rows are ill-conditioned,
        # which would trip a device-side assert in this gather.
        num_cells = int(rgb_cells.shape[1])
        flat_idx = flat_idx.to(torch.long).clamp(0, max(num_cells - 1, 0))
        return rgb_cells.gather(1, flat_idx.view(-1, 1, 1).expand(-1, 1, 3)).squeeze(1)

    def _sample_discrete_uv_from_mass(
        self,
        mass: torch.Tensor,
        *,
        h: int,
        w: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Sanitize and sample via inverse-CDF rather than torch.multinomial.
        # multinomial on CUDA has been observed to emit out-of-range indices
        # (including >= num_classes) when rows are ill-conditioned, which
        # then trips a device-side assert in the downstream gather. An
        # explicit cumsum + searchsorted cannot OOB and is easier to clamp
        # against the actual tensor dimension.
        num_cols = int(mass.shape[1])
        max_idx = max(num_cols - 1, 0)
        mass = torch.nan_to_num(mass, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        row_sums = mass.sum(dim=1, keepdim=True)
        mass = torch.where(
            row_sums > 0,
            mass,
            torch.ones_like(mass),
        )
        row_sums = mass.sum(dim=1, keepdim=True).clamp_min(1e-30)
        cdf = mass.cumsum(dim=1) / row_sums
        # Force the final CDF value to exactly 1.0 so searchsorted with
        # u in [0,1) cannot return num_cols.
        if num_cols > 0:
            cdf = cdf.clone()
            cdf[:, -1] = 1.0
        u = torch.rand(mass.shape[0], device=self.device, dtype=mass.dtype)
        sampled_idx = torch.searchsorted(cdf, u.unsqueeze(1)).squeeze(1).to(torch.long)
        sampled_idx = torch.where(
            (sampled_idx >= 0) & (sampled_idx <= max_idx),
            sampled_idx,
            torch.zeros_like(sampled_idx),
        )
        row = torch.div(sampled_idx, w, rounding_mode="floor")
        col = sampled_idx - (row * w)
        jitter_u = 0.5
        jitter_v = 0.5
        uv01 = torch.stack(
            [
                (col.float() + jitter_u) / float(w),
                (row.float() + jitter_v) / float(h),
            ],
            dim=-1,
        ).clamp(1e-6, 1.0 - 1e-6)
        mass_sel = mass.gather(1, sampled_idx.unsqueeze(1)).squeeze(1)
        return sampled_idx, uv01, mass_sel

    def _uv_to_dir_and_jacobian(
        self,
        uv01: torch.Tensor,
        axis: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        radius: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proposal_domain == "perspective":
            dirs_world = perspective_uv_to_dir(
                uv01,
                axis,
                theta_c,
                radius=radius,
                perspective_scale=self.perspective_scale,
            )
            jac = perspective_uv_jacobian(
                uv01,
                theta_c,
                radius=radius,
                perspective_scale=self.perspective_scale,
            )
        else:
            dirs_world = cap_uv_to_dir(
                uv01,
                axis,
                theta_c,
                parameterization=self.cap_parameterization,
            )
            jac = cap_uv_jacobian(
                uv01,
                theta_c,
                parameterization=self.cap_parameterization,
            )
        return dirs_world, jac

    def _uv_jacobian(
        self,
        uv01: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        radius: float,
    ) -> torch.Tensor:
        if self.proposal_domain == "perspective":
            return perspective_uv_jacobian(
                uv01,
                theta_c,
                radius=radius,
                perspective_scale=self.perspective_scale,
            )
        return cap_uv_jacobian(
            uv01,
            theta_c,
            parameterization=self.cap_parameterization,
        )

    def _dir_to_uv_and_inside(
        self,
        dirs_world: torch.Tensor,
        axis: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        radius: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proposal_domain == "perspective":
            uv01, inside = perspective_dir_to_uv(
                dirs_world,
                axis,
                theta_c,
                radius=radius,
                perspective_scale=self.perspective_scale,
            )
            return uv01, inside

        uv01, _theta, inside = cap_dir_to_uv(
            dirs_world,
            axis,
            theta_c,
            parameterization=self.cap_parameterization,
        )
        return uv01, inside

    def _sample_uniform_cap_from_theta_c(
        self,
        axis: torch.Tensor,
        theta_c: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        uv01 = torch.rand((int(axis.shape[0]), 2), device=self.device, dtype=dtype)
        dirs_world = cap_uv_to_dir(
            uv01,
            axis,
            theta_c,
            parameterization="equal_area_square",
        )
        solid_angle = (2.0 * torch.pi * (1.0 - torch.cos(theta_c))).clamp(min=1e-12)
        q_dir = torch.reciprocal(solid_angle)
        return dirs_world, q_dir

    @torch.no_grad()
    def sample_rgb_biased_dirs_pdf_radiance(
        self,
        point: torch.Tensor,
        *,
        center: torch.Tensor,
        radius: float | torch.Tensor,
        max_distance: float | torch.Tensor,
        active_mask: torch.Tensor | None = None,
        interpolation: str = "piecewise",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.is_rgb_discrete_model():
            raise RuntimeError(
                "Biased RGB discrete sampling requested for a checkpoint that does not predict channel-conditioned RGB."
            )
        if interpolation not in {"piecewise", "bilinear"}:
            raise ValueError(
                f"Unsupported interpolation '{interpolation}'. Expected 'piecewise' or 'bilinear'."
            )

        start_time = time.perf_counter() if self.timing_enabled else None
        try:
            stage_t0 = time.perf_counter() if self.timing_stages_enabled else None
            n = int(point.shape[0])
            if n == 0:
                empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
                empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
                empty_rgb = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
                return empty_vec, empty_pdf, empty_rgb

            point_t = point.to(device=self.device, dtype=torch.float32)
            center_t = self._prepare_center(center, n=n, dtype=point_t.dtype)
            radius_t = self._prepare_scalar_param(radius, n=n, dtype=point_t.dtype, name="radius")
            max_dist_t = self._prepare_scalar_param(max_distance, n=n, dtype=point_t.dtype, name="max_distance")
            if active_mask is None:
                active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
            else:
                active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
                if int(active_mask_t.shape[0]) != n:
                    raise ValueError(
                        "active_mask length mismatch in sample_rgb_biased_dirs_pdf_radiance: "
                        f"got {active_mask_t.shape[0]}, expected {n}."
                    )
            dist = torch.norm(point_t - center_t, dim=-1)
            finite_mask = torch.isfinite(point_t).all(dim=-1) & torch.isfinite(dist)
            tol_t = torch.maximum(
                torch.full((n,), 1e-6, device=self.device, dtype=point_t.dtype),
                1e-5 * max_dist_t,
            )
            inside_mask = dist <= (max_dist_t + tol_t)
            outside_mask = active_mask_t & finite_mask & (~inside_mask)
            nonfinite_mask = active_mask_t & (~finite_mask)
            valid_mask = active_mask_t & finite_mask & inside_mask
            self._accumulate_query_stats(
                point=point_t,
                finite_mask=finite_mask,
                inside_mask=inside_mask,
                source="sample_rgb_biased_dirs_pdf_radiance",
                active_mask=active_mask_t,
            )
            if self.timing_stages_enabled and stage_t0 is not None:
                self._timing_sample_dirs_stage_mask_valid_seconds += (time.perf_counter() - stage_t0)

            dirs_world_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
            rgb_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            if not bool(torch.any(valid_mask)):
                return dirs_world_full, q_dir_full, rgb_full

            stage_t1 = time.perf_counter() if self.timing_stages_enabled else None
            invalid_active = active_mask_t & (~valid_mask)
            if bool(torch.any(invalid_active)) and (not self._warned_invalid_query_points):
                dropped = int(invalid_active.sum().item())
                dropped_nonfinite = int(nonfinite_mask.sum().item())
                dropped_outside = int(outside_mask.sum().item())
                finite_d = dist[finite_mask]
                max_dist_finite = float(finite_d.max().item()) if finite_d.numel() > 0 else float("nan")
                max_dist_invalid = float(max_dist_t[invalid_active].max().item()) if bool(torch.any(invalid_active)) else float("nan")
                print(
                    "[ImportanceSampling] Dropping invalid/out-of-support query points "
                    "in sample_rgb_biased_dirs_pdf_radiance: "
                    f"{dropped}/{n} (nonfinite={dropped_nonfinite}, outside={dropped_outside}, "
                    f"max_finite_distance={max_dist_finite:.6g}, max_distance={max_dist_invalid:.6g})."
                )
                self._warned_invalid_query_points = True

            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
            point_v = point_t[valid_idx]
            center_v = center_t[valid_idx]
            radius_v = radius_t[valid_idx]
            max_distance_v = max_dist_t[valid_idx]
            theta_c = theta_c_from_point(point_v, center_v, radius_v)
            condition = self._build_condition(
                point_v,
                center_v,
                theta_c,
                max_distance=max_distance_v,
                enforce_max_distance=False,
            )
            if condition.shape[1] != self.condition_dim:
                raise ValueError(
                    "Importance-sampling condition dimension mismatch: "
                    f"model expects {self.condition_dim}, built {condition.shape[1]}."
                )
            if self.timing_stages_enabled and stage_t1 is not None:
                self._timing_sample_dirs_stage_build_condition_seconds += (time.perf_counter() - stage_t1)

            stage_t2 = time.perf_counter() if self.timing_stages_enabled else None
            rgb_map = self._predict_discrete_rgb_linear_map_tiled(condition)
            if self.timing_stages_enabled and stage_t2 is not None:
                self._timing_sample_dirs_stage_model_sampling_seconds += (time.perf_counter() - stage_t2)

            stage_t3 = time.perf_counter() if self.timing_stages_enabled else None
            # Canonical biased RGB estimator: sample discrete cells using
            # luminance(cell_rgb) * cell-mean sphcap Jacobian, then use the
            # same cell RGB/PDF for both NEE and MIS. The older continuous
            # bilinear estimator is still worth exploring later as a separate
            # mode once this discrete estimator is validated end-to-end.
            density_grid = self._discrete_rgb_biased_cell_mass_grid(rgb_map, theta_c)
            # Scrub the per-cell masses before reducing — any NaN/Inf here
            # would propagate into total_mass and later poison torch.multinomial.
            density_grid = torch.nan_to_num(
                density_grid, nan=0.0, posinf=0.0, neginf=0.0
            ).clamp_min(0.0)
            total_mass = density_grid.reshape(int(density_grid.shape[0]), -1).sum(dim=1)
            axis = center_v - point_v
            h = int(density_grid.shape[1])
            w = int(density_grid.shape[2])
            # Require a finite, non-subnormal total before trusting the
            # discrete sampler; everything else falls back to the uniform cap.
            density_valid = torch.isfinite(total_mass) & (total_mass > 1e-20)
            dirs_valid = torch.zeros((int(valid_idx.shape[0]), 3), device=self.device, dtype=point_v.dtype)
            q_valid = torch.zeros((int(valid_idx.shape[0]),), device=self.device, dtype=point_v.dtype)
            rgb_valid = torch.zeros((int(valid_idx.shape[0]), 3), device=self.device, dtype=point_v.dtype)

            if bool(torch.any(density_valid)):
                idx_density = torch.nonzero(density_valid, as_tuple=False).squeeze(1)
                if interpolation == "bilinear":
                    density_sub = density_grid[idx_density]
                    uv01, p_uv_density, _bilinear_ok = self._sample_exact_bilinear_uv(density_sub)
                    dirs_density, jac_density = self._uv_to_dir_and_jacobian(
                        uv01,
                        axis[idx_density],
                        theta_c[idx_density],
                        radius=radius_v[idx_density],
                    )
                    rgb_density = self._lookup_bilinear_grid_uv(uv01, rgb_map[idx_density])
                    q_density = p_uv_density / jac_density.clamp(min=1e-12)
                    q_density = torch.nan_to_num(q_density, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
                else:
                    selected_idx, uv01, selected_mass = self._sample_discrete_uv_from_mass(
                        density_grid[idx_density].reshape(int(idx_density.shape[0]), h * w),
                        h=h,
                        w=w,
                        dtype=point_v.dtype,
                    )
                    dirs_density, jac_density = self._uv_to_dir_and_jacobian(
                        uv01,
                        axis[idx_density],
                        theta_c[idx_density],
                        radius=radius_v[idx_density],
                    )
                    rgb_cells = rgb_map[idx_density].permute(0, 2, 3, 1).reshape(int(idx_density.shape[0]), h * w, 3)
                    rgb_density = self._lookup_rgb_for_flat_idx(rgb_cells, selected_idx)
                    p_cell = selected_mass / total_mass[idx_density].clamp(min=1e-12)
                    p_uv = p_cell * float(h * w)
                    q_density = p_uv / jac_density.clamp(min=1e-12)
                    q_density = torch.nan_to_num(q_density, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)

                dirs_valid[idx_density] = dirs_density
                q_valid[idx_density] = q_density
                rgb_valid[idx_density] = rgb_density

            if bool(torch.any(~density_valid)):
                idx_uniform = torch.nonzero(~density_valid, as_tuple=False).squeeze(1)
                dirs_uniform, q_uniform = self._sample_uniform_cap_from_theta_c(
                    axis[idx_uniform],
                    theta_c[idx_uniform],
                    dtype=point_v.dtype,
                )
                dirs_valid[idx_uniform] = dirs_uniform
                q_valid[idx_uniform] = q_uniform

            dirs_world_full[valid_idx] = dirs_valid
            q_dir_full[valid_idx] = q_valid
            rgb_full[valid_idx] = rgb_valid
            if self.timing_stages_enabled and stage_t3 is not None:
                self._timing_sample_dirs_stage_map_and_pdf_seconds += (time.perf_counter() - stage_t3)
            return dirs_world_full, q_dir_full, rgb_full
        finally:
            if self.timing_enabled and start_time is not None:
                self._timing_sample_dirs_calls += 1
                self._timing_sample_dirs_seconds += (time.perf_counter() - start_time)

    @torch.no_grad()
    def sample_dirs_and_pdf(
        self,
        point: torch.Tensor,
        *,
        center: torch.Tensor,
        radius: float | torch.Tensor,
        max_distance: float | torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start_time = time.perf_counter() if self.timing_enabled else None
        try:
            stage_t0 = time.perf_counter() if self.timing_stages_enabled else None
            n = int(point.shape[0])
            if n == 0:
                empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
                empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
                return empty_vec, empty_pdf

            point_t = point.to(device=self.device, dtype=torch.float32)
            center_t = self._prepare_center(center, n=n, dtype=point_t.dtype)
            radius_t = self._prepare_scalar_param(radius, n=n, dtype=point_t.dtype, name="radius")
            max_dist_t = self._prepare_scalar_param(max_distance, n=n, dtype=point_t.dtype, name="max_distance")
            if active_mask is None:
                active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
            else:
                active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
                if int(active_mask_t.shape[0]) != n:
                    raise ValueError(f"active_mask length mismatch in sample_dirs_and_pdf: got {active_mask_t.shape[0]}, expected {n}.")
            dist = torch.norm(point_t - center_t, dim=-1)
            finite_mask = torch.isfinite(point_t).all(dim=-1) & torch.isfinite(dist)
            tol_t = torch.maximum(
                torch.full((n,), 1e-6, device=self.device, dtype=point_t.dtype),
                1e-5 * max_dist_t,
            )
            inside_mask = dist <= (max_dist_t + tol_t)
            outside_mask = active_mask_t & finite_mask & (~inside_mask)
            nonfinite_mask = active_mask_t & (~finite_mask)
            valid_mask = active_mask_t & finite_mask & inside_mask
            self._accumulate_query_stats(
                point=point_t,
                finite_mask=finite_mask,
                inside_mask=inside_mask,
                source="sample_dirs_and_pdf",
                active_mask=active_mask_t,
            )
            if self.timing_stages_enabled and stage_t0 is not None:
                self._timing_sample_dirs_stage_mask_valid_seconds += (time.perf_counter() - stage_t0)

            dirs_world_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
            if not bool(torch.any(valid_mask)):
                return dirs_world_full, q_dir_full

            stage_t1 = time.perf_counter() if self.timing_stages_enabled else None
            invalid_active = active_mask_t & (~valid_mask)
            if bool(torch.any(invalid_active)) and (not self._warned_invalid_query_points):
                dropped = int(invalid_active.sum().item())
                dropped_nonfinite = int(nonfinite_mask.sum().item())
                dropped_outside = int(outside_mask.sum().item())
                finite_d = dist[finite_mask]
                max_dist_finite = float(finite_d.max().item()) if finite_d.numel() > 0 else float("nan")
                max_dist_invalid = float(max_dist_t[invalid_active].max().item()) if bool(torch.any(invalid_active)) else float("nan")
                print(
                    "[ImportanceSampling] Dropping invalid/out-of-support query points "
                    "in sample_dirs_and_pdf: "
                    f"{dropped}/{n} (nonfinite={dropped_nonfinite}, outside={dropped_outside}, "
                    f"max_finite_distance={max_dist_finite:.6g}, max_distance={max_dist_invalid:.6g})."
                )
                self._warned_invalid_query_points = True

            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
            point_v = point_t[valid_idx]
            center_v = center_t[valid_idx]
            radius_v = radius_t[valid_idx]
            max_distance_v = max_dist_t[valid_idx]
            theta_c = theta_c_from_point(point_v, center_v, radius_v)
            condition = self._build_condition(
                point_v,
                center_v,
                theta_c,
                max_distance=max_distance_v,
                enforce_max_distance=False,
            )
            if condition.shape[1] != self.condition_dim:
                raise ValueError(
                    "Importance-sampling condition dimension mismatch: "
                    f"model expects {self.condition_dim}, built {condition.shape[1]}."
                )
            if self.timing_stages_enabled and stage_t1 is not None:
                self._timing_sample_dirs_stage_build_condition_seconds += (time.perf_counter() - stage_t1)

            stage_t2 = time.perf_counter() if self.timing_stages_enabled else None
            uv01 = None
            log_prob = None
            log_map = None
            rgb_map = None
            if self._is_discrete_grid():
                if self.is_rgb_discrete_model():
                    rgb_map = self._predict_discrete_rgb_linear_map_tiled(condition)
                else:
                    log_map = self._predict_discrete_log_map_tiled(condition)
            else:
                uv01, log_prob = self._sample_uv_and_log_prob(condition)
            if self.timing_stages_enabled and stage_t2 is not None:
                self._timing_sample_dirs_stage_model_sampling_seconds += (time.perf_counter() - stage_t2)

            stage_t3 = time.perf_counter() if self.timing_stages_enabled else None
            axis = center_v - point_v
            if self._is_discrete_grid():
                if self.is_rgb_discrete_model():
                    density_grid = self._discrete_rgb_density_grid(
                        rgb_map,
                        theta_c,
                        radius=radius_v,
                    )
                    uv01, p_uv, density_valid = self._sample_exact_bilinear_uv(density_grid)
                    dirs_world = torch.zeros((int(valid_idx.shape[0]), 3), device=self.device, dtype=point_v.dtype)
                    q_dir = torch.zeros((int(valid_idx.shape[0]),), device=self.device, dtype=point_v.dtype)
                    if bool(torch.any(density_valid)):
                        idx_density = torch.nonzero(density_valid, as_tuple=False).squeeze(1)
                        dirs_density, jac_density = self._uv_to_dir_and_jacobian(
                            uv01[idx_density],
                            axis[idx_density],
                            theta_c[idx_density],
                            radius=radius_v[idx_density],
                        )
                        q_density = p_uv[idx_density] / jac_density.clamp(min=1e-12)
                        q_density = torch.nan_to_num(q_density, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
                        dirs_world[idx_density] = dirs_density
                        q_dir[idx_density] = q_density
                    if bool(torch.any(~density_valid)):
                        idx_uniform = torch.nonzero(~density_valid, as_tuple=False).squeeze(1)
                        dirs_uniform, q_uniform = self._sample_uniform_cap_from_theta_c(
                            axis[idx_uniform],
                            theta_c[idx_uniform],
                            dtype=point_v.dtype,
                        )
                        dirs_world[idx_uniform] = dirs_uniform
                        q_dir[idx_uniform] = q_uniform
                else:
                    mass, h, w = self._discrete_mass_table(log_map)
                    _sampled_idx, uv01, mass_sel = self._sample_discrete_uv_from_mass(
                        mass,
                        h=h,
                        w=w,
                        dtype=point_v.dtype,
                    )
                    dirs_world, jac = self._uv_to_dir_and_jacobian(
                        uv01,
                        axis,
                        theta_c,
                        radius=radius_v,
                    )
                    p_uv = mass_sel * float(h * w)
                    q_dir = p_uv / jac
                    q_dir = torch.nan_to_num(q_dir, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            else:
                uv01 = torch.clamp(uv01, 1e-6, 1.0 - 1e-6)
                dirs_world, jac = self._uv_to_dir_and_jacobian(
                    uv01,
                    axis,
                    theta_c,
                    radius=radius_v,
                )
                p_uv = torch.exp(torch.clamp(log_prob, min=-80.0, max=80.0))
                q_dir = p_uv / jac
                q_dir = torch.nan_to_num(q_dir, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)

            dirs_world_full[valid_idx] = dirs_world
            q_dir_full[valid_idx] = q_dir
            if self.timing_stages_enabled and stage_t3 is not None:
                self._timing_sample_dirs_stage_map_and_pdf_seconds += (time.perf_counter() - stage_t3)
            return dirs_world_full, q_dir_full
        finally:
            if self.timing_enabled and start_time is not None:
                self._timing_sample_dirs_calls += 1
                self._timing_sample_dirs_seconds += (time.perf_counter() - start_time)

    @torch.no_grad()
    def pdf_dirs(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        center: torch.Tensor,
        radius: float | torch.Tensor,
        max_distance: float | torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        start_time = time.perf_counter() if self.timing_enabled else None
        try:
            n = int(point.shape[0])
            if n == 0:
                return torch.zeros((0,), device=self.device, dtype=torch.float32)

            point_t = point.to(device=self.device, dtype=torch.float32)
            dirs_t = dirs_world.to(device=self.device, dtype=torch.float32)
            center_t = self._prepare_center(center, n=n, dtype=point_t.dtype)
            radius_t = self._prepare_scalar_param(radius, n=n, dtype=point_t.dtype, name="radius")
            max_dist_t = self._prepare_scalar_param(max_distance, n=n, dtype=point_t.dtype, name="max_distance")
            if active_mask is None:
                active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
            else:
                active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
                if int(active_mask_t.shape[0]) != n:
                    raise ValueError(f"active_mask length mismatch in pdf_dirs: got {active_mask_t.shape[0]}, expected {n}.")
            dist = torch.norm(point_t - center_t, dim=-1)
            finite_mask = (
                torch.isfinite(point_t).all(dim=-1)
                & torch.isfinite(dirs_t).all(dim=-1)
                & torch.isfinite(dist)
            )
            dir_norm_ok = torch.norm(dirs_t, dim=-1) > 1e-12
            tol_t = torch.maximum(
                torch.full((n,), 1e-6, device=self.device, dtype=point_t.dtype),
                1e-5 * max_dist_t,
            )
            inside_mask = dist <= (max_dist_t + tol_t)
            invalid_aux_mask = active_mask_t & finite_mask & inside_mask & (~dir_norm_ok)
            valid_mask = active_mask_t & finite_mask & dir_norm_ok & inside_mask
            self._accumulate_query_stats(
                point=point_t,
                finite_mask=finite_mask,
                inside_mask=inside_mask,
                source="pdf_dirs",
                invalid_aux_mask=invalid_aux_mask,
                active_mask=active_mask_t,
            )

            q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
            if not bool(torch.any(valid_mask)):
                return q_dir_full

            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
            point_v = point_t[valid_idx]
            dirs_v = dirs_t[valid_idx]
            center_v = center_t[valid_idx]
            radius_v = radius_t[valid_idx]
            max_distance_v = max_dist_t[valid_idx]
            theta_c = theta_c_from_point(point_v, center_v, radius_v)
            condition = self._build_condition(
                point_v,
                center_v,
                theta_c,
                max_distance=max_distance_v,
                enforce_max_distance=False,
            )
            if condition.shape[1] != self.condition_dim:
                raise ValueError(
                    "Importance-sampling condition dimension mismatch: "
                    f"model expects {self.condition_dim}, built {condition.shape[1]}."
                )

            axis = center_v - point_v
            uv01, inside_cap = self._dir_to_uv_and_inside(
                dirs_v,
                axis,
                theta_c,
                radius=radius_v,
            )
            # Keep PDF queries away from the exact cap pole (u=0), where
            # theta-parameterized Jacobians become numerically singular.
            # This matches sample_dirs_and_pdf(), which already uses [1e-6, 1-1e-6].
            uv01_eval = torch.stack(
                [
                    torch.clamp(uv01[:, 0], 1e-6, 1.0 - 1e-6),
                    torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-6),
                ],
                dim=-1,
            )
            if self._is_discrete_grid():
                if self.is_rgb_discrete_model():
                    rgb_map = self._predict_discrete_rgb_linear_map_tiled(condition)
                    density_grid = self._discrete_rgb_density_grid(
                        rgb_map,
                        theta_c,
                        radius=radius_v,
                    )
                    dist_info = self._exact_bilinear_distribution_from_grid(density_grid)
                    scalar_uv = self._lookup_bilinear_grid_uv(uv01_eval, density_grid)
                    p_uv = torch.zeros_like(scalar_uv)
                    nonzero_mass = dist_info["total_mass"] > 0.0
                    if bool(torch.any(nonzero_mass)):
                        p_uv[nonzero_mass] = (
                            scalar_uv[nonzero_mass]
                            / dist_info["total_mass"][nonzero_mass].clamp(min=1e-12)
                        )
                else:
                    log_map = self._predict_discrete_log_map_tiled(condition)
                    mass, h, w = self._discrete_mass_table(log_map)
                    mass_uv, _ = self._lookup_mass_for_uv(uv01_eval, mass, h, w)
                    p_uv = mass_uv * float(h * w)
            else:
                log_prob = self._model_log_prob_tiled(uv01_eval, condition)
                p_uv = torch.exp(torch.clamp(log_prob, min=-80.0, max=80.0))

            jac = self._uv_jacobian(
                uv01_eval,
                theta_c,
                radius=radius_v,
            )
            q_dir = p_uv / jac
            if self._is_discrete_grid() and self.is_rgb_discrete_model():
                zero_mass = dist_info["total_mass"] <= 0.0
                if bool(torch.any(zero_mass)):
                    solid_angle = (2.0 * torch.pi * (1.0 - torch.cos(theta_c[zero_mass]))).clamp(min=1e-12)
                    q_dir[zero_mass] = torch.reciprocal(solid_angle)
            q_dir = torch.where(inside_cap, q_dir, torch.zeros_like(q_dir))
            q_dir = torch.nan_to_num(q_dir, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            q_dir_full[valid_idx] = q_dir
            return q_dir_full
        finally:
            if self.timing_enabled and start_time is not None:
                self._timing_pdf_dirs_calls += 1
                self._timing_pdf_dirs_seconds += (time.perf_counter() - start_time)

    @torch.no_grad()
    def pdf_and_cellrgb_biased_for_dir(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        center: torch.Tensor,
        radius: float | torch.Tensor,
        max_distance: float | torch.Tensor,
        active_mask: torch.Tensor | None = None,
        interpolation: str = "piecewise",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_rgb_discrete_model():
            raise RuntimeError(
                "Biased RGB discrete PDF requested for a checkpoint that does not predict channel-conditioned RGB."
            )
        if interpolation not in {"piecewise", "bilinear"}:
            raise ValueError(
                f"Unsupported interpolation '{interpolation}'. Expected 'piecewise' or 'bilinear'."
            )

        start_time = time.perf_counter() if self.timing_enabled else None
        try:
            n = int(point.shape[0])
            q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
            rgb_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            if n == 0:
                return q_dir_full, rgb_full

            point_t = point.to(device=self.device, dtype=torch.float32)
            dirs_t = dirs_world.to(device=self.device, dtype=torch.float32)
            center_t = self._prepare_center(center, n=n, dtype=point_t.dtype)
            radius_t = self._prepare_scalar_param(radius, n=n, dtype=point_t.dtype, name="radius")
            max_dist_t = self._prepare_scalar_param(max_distance, n=n, dtype=point_t.dtype, name="max_distance")
            if active_mask is None:
                active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
            else:
                active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
                if int(active_mask_t.shape[0]) != n:
                    raise ValueError(
                        "active_mask length mismatch in pdf_and_cellrgb_biased_for_dir: "
                        f"got {active_mask_t.shape[0]}, expected {n}."
                    )
            dist = torch.norm(point_t - center_t, dim=-1)
            finite_mask = (
                torch.isfinite(point_t).all(dim=-1)
                & torch.isfinite(dirs_t).all(dim=-1)
                & torch.isfinite(dist)
            )
            dir_norm_ok = torch.norm(dirs_t, dim=-1) > 1e-12
            tol_t = torch.maximum(
                torch.full((n,), 1e-6, device=self.device, dtype=point_t.dtype),
                1e-5 * max_dist_t,
            )
            inside_mask = dist <= (max_dist_t + tol_t)
            invalid_aux_mask = active_mask_t & finite_mask & inside_mask & (~dir_norm_ok)
            valid_mask = active_mask_t & finite_mask & dir_norm_ok & inside_mask
            self._accumulate_query_stats(
                point=point_t,
                finite_mask=finite_mask,
                inside_mask=inside_mask,
                source="pdf_and_cellrgb_biased_for_dir",
                invalid_aux_mask=invalid_aux_mask,
                active_mask=active_mask_t,
            )
            if not bool(torch.any(valid_mask)):
                return q_dir_full, rgb_full

            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
            point_v = point_t[valid_idx]
            dirs_v = dirs_t[valid_idx]
            center_v = center_t[valid_idx]
            radius_v = radius_t[valid_idx]
            max_distance_v = max_dist_t[valid_idx]
            theta_c = theta_c_from_point(point_v, center_v, radius_v)
            condition = self._build_condition(
                point_v,
                center_v,
                theta_c,
                max_distance=max_distance_v,
                enforce_max_distance=False,
            )
            if condition.shape[1] != self.condition_dim:
                raise ValueError(
                    "Importance-sampling condition dimension mismatch: "
                    f"model expects {self.condition_dim}, built {condition.shape[1]}."
                )

            axis = center_v - point_v
            uv01, inside_cap = self._dir_to_uv_and_inside(
                dirs_v,
                axis,
                theta_c,
                radius=radius_v,
            )
            uv01_eval = torch.stack(
                [
                    torch.clamp(uv01[:, 0], 0.0, 1.0 - 1e-7),
                    torch.clamp(uv01[:, 1], 0.0, 1.0 - 1e-7),
                ],
                dim=-1,
            )
            rgb_map = self._predict_discrete_rgb_linear_map_tiled(condition)
            mass_grid = self._discrete_rgb_biased_cell_mass_grid(rgb_map, theta_c, radius=radius_v)
            h = int(mass_grid.shape[1])
            w = int(mass_grid.shape[2])
            jac = self._uv_jacobian(
                uv01_eval,
                theta_c,
                radius=radius_v,
            )
            if interpolation == "bilinear":
                dist_info = self._exact_bilinear_distribution_from_grid(mass_grid)
                total_mass = dist_info["total_mass"]
                mass_uv = self._lookup_bilinear_grid_uv(uv01_eval, mass_grid)
                p_uv = torch.where(
                    total_mass > 0.0,
                    mass_uv / total_mass.clamp(min=1e-12),
                    torch.zeros_like(mass_uv),
                )
                selected_rgb = self._lookup_bilinear_grid_uv(uv01_eval, rgb_map)
            else:
                col = torch.clamp((uv01_eval[:, 0] * float(w)).long(), 0, w - 1)
                row = torch.clamp((uv01_eval[:, 1] * float(h)).long(), 0, h - 1)
                target_cell = row * w + col
                mass_flat = mass_grid.reshape(int(mass_grid.shape[0]), h * w)
                total_mass = mass_flat.sum(dim=1)
                selected_mass = mass_flat.gather(1, target_cell.unsqueeze(1)).squeeze(1)
                rgb_cells = rgb_map.permute(0, 2, 3, 1).reshape(int(rgb_map.shape[0]), h * w, 3)
                selected_rgb = self._lookup_rgb_for_flat_idx(rgb_cells, target_cell)
                p_cell = selected_mass / total_mass.clamp(min=1e-12)
                p_uv = p_cell * float(h * w)
            q_dir = p_uv / jac.clamp(min=1e-12)
            has_mass = total_mass > 0.0
            q_dir = torch.where(inside_cap & has_mass, q_dir, torch.zeros_like(q_dir))
            q_dir = torch.nan_to_num(q_dir, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            selected_rgb = torch.where(
                (inside_cap & has_mass).unsqueeze(-1),
                selected_rgb,
                torch.zeros_like(selected_rgb),
            )
            q_dir_full[valid_idx] = q_dir
            rgb_full[valid_idx] = selected_rgb
            return q_dir_full, rgb_full
        finally:
            if self.timing_enabled and start_time is not None:
                self._timing_pdf_dirs_calls += 1
                self._timing_pdf_dirs_seconds += (time.perf_counter() - start_time)


class TeacherRadianceEvaluator:
    def __init__(
        self,
        *,
        device: torch.device,
        max_batch: int,
        center: torch.Tensor,
        bbox_min: torch.Tensor,
        bbox_span: torch.Tensor,
        radiance_scale: float,
        radius_compensation: float,
        component_output_mode: str,
    ) -> None:
        self.device = device
        self.max_batch = int(max_batch)
        self.center = center
        self.bbox_min = bbox_min
        self.bbox_span = bbox_span
        self.radiance_scale = float(radiance_scale)
        self.radius_compensation = float(radius_compensation)

        self.teacher_component_output_mode = str(component_output_mode).lower()
        if self.teacher_component_output_mode not in {"radiance", "px", "pw", "pwk", "invcos"}:
            raise ValueError(
                "Unsupported teacher_component_output_mode "
                f"'{self.teacher_component_output_mode}'. Expected one of: radiance, px, pw, pwk, invcos."
            )

        self.teacher_mode = None
        self.teacher_model = None
        self.teacher_model_cfg = None
        self.teacher_nf_cfg = None
        self.teacher_nf_ckpt_path = None
        self.teacher_nf_experiment_dir = ""
        self.teacher_photon_experiment_dir = ""
        self.teacher_binning_experiment_dir = ""

        self.teacher_coords_dir = None
        self.teacher_dir_space = None
        self.teacher_dir_frame_mode = "mesh_normal"
        self.teacher_channel_conditioning = False
        self.teacher_hemisphere_conditioning = False
        self.teacher_condition_dim = None
        self.teacher_dual_disk_mode = False
        self.teacher_hemisphere_base_dim = None
        self.teacher_hemisphere_net = None
        self.teacher_L_int = None
        self.teacher_shell_center = None
        self.teacher_shell_radius = None
        self.teacher_spatial_is_train = False
        self.teacher_world_to_train = None
        self.teacher_normal_to_train = None
        self.teacher_dir_to_train = None
        self.teacher_eval_tile_size = int(max_batch)

        self._teacher_scene_ready = False
        self._teacher_warned_missing_prim = False
        self._scene_shapes = []

    def is_enabled(self) -> bool:
        return self.teacher_model is not None and self.teacher_mode is not None

    def configure(
        self,
        props: mi.Properties,
        *,
        teacher_nf_experiment_dir: str,
        teacher_photon_experiment_dir: str,
        teacher_binning_experiment_dir: str,
        teacher_eval_tile_size: int,
    ) -> None:
        self.teacher_nf_experiment_dir = str(teacher_nf_experiment_dir or "")
        self.teacher_photon_experiment_dir = str(teacher_photon_experiment_dir or "")
        self.teacher_binning_experiment_dir = str(teacher_binning_experiment_dir or "")
        self.teacher_eval_tile_size = int(teacher_eval_tile_size)

        self._init_teacher(props)
        self._init_teacher_transform(props)

    def on_scene_changed(self, scene_shapes: list) -> None:
        self._scene_shapes = list(scene_shapes)
        if self.teacher_mode == "binning":
            self._teacher_scene_ready = False
            self.teacher_shape_sig_lut = None

    def ensure_scene_setup(self, scene: mi.Scene) -> None:
        if self.teacher_mode != "binning" or self._teacher_scene_ready:
            return

        scene_shape_sigs = [_shape_signature(shape) for shape in scene.shapes()]
        shape_sig_lut = torch.full(
            (len(scene_shape_sigs),),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        missing = []
        for idx, sig in enumerate(scene_shape_sigs):
            row = self._teacher_sig_to_row.get(sig, -1)
            shape_sig_lut[idx] = row
            if row < 0:
                missing.append(idx)
        if missing:
            print(
                f"[Warning] {len(missing)} scene shapes missing signature matches in atlas. "
                "These shapes will be ignored (p(x)=0 for unmatched intersections)."
            )
            if len(missing) <= 10:
                print(f"[Warning] Missing shape indices: {missing}")
        self.teacher_shape_sig_lut = shape_sig_lut
        self._teacher_scene_ready = True

    def _init_teacher(self, props: mi.Properties) -> None:
        if not self.teacher_nf_experiment_dir:
            raise ValueError(
                "teacher_nf_experiment_dir is required when distilled_ckpt_path is not provided."
            )
        use_photon = bool(self.teacher_photon_experiment_dir)
        use_binning = bool(self.teacher_binning_experiment_dir)
        if use_photon == use_binning:
            raise ValueError(
                "Provide exactly one of teacher_photon_experiment_dir or teacher_binning_experiment_dir."
            )

        nf_cfg_path = os.path.join(self.teacher_nf_experiment_dir, "config.yaml")
        if not os.path.exists(nf_cfg_path):
            raise FileNotFoundError(f"config.yaml not found in {self.teacher_nf_experiment_dir}")
        nf_cfg = load_yaml(nf_cfg_path)
        nf_args = CfgNamespace(nf_cfg, cfg_path=nf_cfg_path)
        nf_args.cfg_path = nf_cfg_path

        models_dict = load_models_from_config(nf_cfg_path)
        model, model_cfg = _select_conditional_model(models_dict)
        model = model.to(self.device)
        ckpt_dir = os.path.join(self.teacher_nf_experiment_dir, "ckpts")
        ckpt_path = _resolve_latest_ckpt_path(ckpt_dir)
        print(
            "[TeacherNF] experiment_dir={exp} resolved_ckpt={ckpt}".format(
                exp=self.teacher_nf_experiment_dir,
                ckpt=ckpt_path,
            )
        )
        ckpt = _load_model_checkpoint(model, ckpt_path, self.device)
        model.eval()

        self.teacher_model = model
        self.teacher_model_cfg = model_cfg
        self.teacher_nf_cfg = nf_args
        self.teacher_nf_ckpt_path = ckpt_path

        self.teacher_channel_conditioning = bool(
            model_cfg.get("channel_conditioning", getattr(nf_args, "channel_conditioning", False))
        )
        self.teacher_hemisphere_conditioning = bool(
            model_cfg.get("hemisphere_conditioning", getattr(nf_args, "hemisphere_conditioning", False))
        )
        self.teacher_condition_dim = int(
            model_cfg.get("condition_dim", getattr(nf_args, "condition_dim", 0) or 0)
        )
        if self.teacher_condition_dim not in (3, 5, 6):
            raise ValueError(
                f"Unsupported condition_dim={self.teacher_condition_dim}; expected 3, 5, or 6."
            )
        self.teacher_L_int = _load_L_int_from_cfg(nf_args, self.device).view(1, 3)

        def _normalize_override(value: str | None) -> str | None:
            if value is None:
                return None
            val = str(value).lower()
            if val in {"", "auto", "none"}:
                return None
            return val

        coords_dir_override = _normalize_override(props.get("coords_dir", None))
        coords_dir = coords_dir_override or getattr(nf_args, "coords_dir", None) or "spherical_full"
        coords_dir = str(coords_dir).lower()
        if coords_dir in {"", "auto", "none"}:
            coords_dir = "spherical_full"

        dir_space_override = _normalize_override(props.get("dir_space", None))
        dir_space = dir_space_override or getattr(nf_args, "dir_space", None)
        if dir_space is None:
            dir_world_space = getattr(nf_args, "dir_world_space", None)
            if dir_world_space is not None:
                dir_space = "world" if bool(dir_world_space) else "local"
            else:
                dir_space = "local"
        dir_space = str(dir_space).lower()
        if dir_space not in {"world", "local"}:
            raise ValueError(f"Unsupported dir_space '{dir_space}'. Expected 'world' or 'local'.")

        dir_frame_mode_override = _normalize_override(props.get("dir_frame_mode", None))
        dir_frame_mode_cfg = getattr(
            nf_args,
            "dir_frame_mode",
            getattr(nf_args, "direction_frame_mode", None),
        )
        dir_frame_mode = resolve_dir_frame_mode(
            dir_frame_mode_override or dir_frame_mode_cfg,
            default="mesh_normal",
        )

        self.teacher_coords_dir = coords_dir
        self.teacher_dir_space = dir_space
        self.teacher_dir_frame_mode = dir_frame_mode
        self.teacher_dual_disk_mode = bool(self.teacher_coords_dir == "dual_disk_orthographic")

        self.teacher_hemisphere_net = None
        self.teacher_hemisphere_base_dim = None
        if self.teacher_dual_disk_mode:
            if self.teacher_condition_dim not in (5, 6):
                raise ValueError(
                    "dual_disk_orthographic teacher requires condition_dim in {5,6} "
                    f"(got {self.teacher_condition_dim})."
                )
            if not self.teacher_channel_conditioning:
                raise ValueError(
                    "dual_disk_orthographic teacher requires channel_conditioning=true in the NF model config."
                )
            if not self.teacher_hemisphere_conditioning:
                raise ValueError(
                    "dual_disk_orthographic teacher requires hemisphere_conditioning=true in the NF model config."
                )
            hem_state = ckpt.get("hemisphere_state_dict", None) if isinstance(ckpt, dict) else None
            if hem_state is None:
                raise ValueError(
                    f"Checkpoint {ckpt_path} is missing hemisphere_state_dict for dual-disk teacher mode."
                )

            hem_cfg_override = props.get("teacher_hemisphere_tcnn_config_path", None)
            hem_cfg_path = hem_cfg_override or model_cfg.get("hemisphere_tcnn_config") or getattr(
                nf_args, "hemisphere_tcnn_config", None
            )
            if not hem_cfg_path:
                raise ValueError(
                    "dual_disk_orthographic teacher requires hemisphere_tcnn_config "
                    "in model config or --teacher_hemisphere_tcnn_config_path."
                )
            hem_cfg_path = str(hem_cfg_path)
            hem_cfg_path = _resolve_path(hem_cfg_path, nf_cfg_path)
            if not os.path.exists(hem_cfg_path):
                raise FileNotFoundError(f"Hemisphere TCNN config not found: {hem_cfg_path}")

            hem_tcnn_cfg = load_tcnn_config(hem_cfg_path)
            hem_input_dim = infer_tcnn_input_dim(hem_tcnn_cfg)
            if hem_input_dim is not None:
                hem_base_dim = int(hem_input_dim) - 3  # subtract RGB one-hot dims
                if hem_base_dim not in (5, 6):
                    raise ValueError(
                        "Hemisphere TCNN input dim must be 8 or 9 (base 5/6 + RGB one-hot 3). "
                        f"Resolved input_dim={hem_input_dim} (base_dim={hem_base_dim})."
                    )
            else:
                hem_base_dim = int(self.teacher_condition_dim)
            self.teacher_hemisphere_base_dim = hem_base_dim
            hem_net = TorchDistillTCNNChannelOneHot(
                tcnn_config=hem_tcnn_cfg,
                base_input_dim=self.teacher_hemisphere_base_dim,
                num_classes=3,
                output_dim=1,
            )
            hem_net.to(self.device).eval()
            hem_net.load_state_dict(hem_state, strict=True)
            self.teacher_hemisphere_net = hem_net

        if use_photon:
            self._init_teacher_photon(self.teacher_photon_experiment_dir, props=props)
        else:
            self._init_teacher_binning(self.teacher_binning_experiment_dir)

        self._init_teacher_spatial()

        print(
            "[TeacherNF] config={cfg} ckpt={ckpt} coords_dir={coords} dir_space={space} dir_frame_mode={frame} "
            "channel_conditioning={ch} hemisphere_conditioning={hemc} condition_dim={cond} hemisphere_base_dim={hemb}".format(
                cfg=nf_cfg_path,
                ckpt=ckpt_path,
                coords=self.teacher_coords_dir,
                space=self.teacher_dir_space,
                frame=self.teacher_dir_frame_mode,
                ch=self.teacher_channel_conditioning,
                hemc=self.teacher_hemisphere_conditioning,
                cond=self.teacher_condition_dim,
                hemb=self.teacher_hemisphere_base_dim,
            )
        )

    def _init_teacher_photon(self, experiment_dir: str, *, props: mi.Properties | None = None) -> None:
        args = getattr(self, "teacher_nf_cfg", None)
        if args is None:
            args = CfgNamespace({}, cfg_path="")

        def _cfg_value(name: str, default):
            if props is not None:
                override = props.get(name, None)
                if override is not None:
                    return override
            return getattr(args, name, default)

        photon_maps_dir = os.path.join(experiment_dir, "photon_maps")
        search_dir = photon_maps_dir if os.path.isdir(photon_maps_dir) else experiment_dir
        photon_map_path = _select_latest_by_pattern(search_dir, "photon_map_epoch*.npz")
        self.teacher_photon_map_path = photon_map_path
        print(f"[TeacherPhoton] photon_map={photon_map_path}")

        data = np.load(photon_map_path)
        pos_r = data.get("positions_r", np.zeros((0, 3), dtype=np.float32))
        pos_g = data.get("positions_g", np.zeros((0, 3), dtype=np.float32))
        pos_b = data.get("positions_b", np.zeros((0, 3), dtype=np.float32))
        dir_r = data.get("directions_r", np.zeros((0, 3), dtype=np.float32))
        dir_g = data.get("directions_g", np.zeros((0, 3), dtype=np.float32))
        dir_b = data.get("directions_b", np.zeros((0, 3), dtype=np.float32))

        positions_by_ch = [pos_r, pos_g, pos_b]
        dirs_by_ch = [dir_r, dir_g, dir_b]
        totals = [int(p.shape[0]) for p in positions_by_ch]
        if sum(totals) == 0:
            raise RuntimeError("Photon map is empty.")

        kdtree_dir = getattr(args, "photon_kdtree_dir", None)
        if not kdtree_dir:
            kdtree_dir = default_kdtree_dir(photon_map_path, photon_maps_dir)
        print(f"[TeacherPhoton] kdtree_dir={kdtree_dir}")

        epoch = parse_epoch_from_path(photon_map_path)
        kdtree_path = None
        try:
            kdtree_path = resolve_kdtree_path(kdtree_dir, epoch=epoch, photon_map_path=photon_map_path)
        except FileNotFoundError:
            kdtree_path = None

        if kdtree_path:
            print(f"[TeacherPhoton] Loading KDTree cache: {kdtree_path}")
            trees, _ = load_kdtrees(kdtree_path)
        else:
            print("[TeacherPhoton] KDTree cache not found; building KD-trees at runtime.")
            trees, totals, _ = build_kdtrees(positions_by_ch, parallel=True, log=print)

        if trees is None:
            raise RuntimeError("Failed to load or build KD-trees.")

        self.teacher_photon_trees = trees
        self.teacher_photon_dirs_by_ch = dirs_by_ch
        self.teacher_photon_totals = totals
        self.teacher_photon_knn_k = int(_cfg_value("photon_knn_k", 50))
        self.teacher_photon_search_k = int(
            _cfg_value("photon_knn_search_k", self.teacher_photon_knn_k * 4)
        )
        estimator_mode = str(_cfg_value("photon_px_estimator", "knn")).strip().lower()
        if estimator_mode in {"fixed", "radius"}:
            estimator_mode = "fixed_radius"
        if estimator_mode not in {"knn", "fixed_radius"}:
            raise ValueError("photon_px_estimator must be one of: knn, fixed_radius")
        self.teacher_photon_estimator_mode = estimator_mode

        fixed_radius_raw = _cfg_value("photon_fixed_radius", None)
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

        self.teacher_photon_use_hemisphere = bool(_cfg_value("photon_use_hemisphere_filter", True))
        if bool(_cfg_value("photon_two_sided_emitters", False)):
            self.teacher_photon_use_hemisphere = False
        self.teacher_photon_allow_k_eff = bool(_cfg_value("photon_allow_k_eff", True))
        workers_val = _cfg_value("photon_kdtree_workers", -1)
        try:
            self.teacher_photon_kdtree_workers = int(workers_val)
        except (TypeError, ValueError):
            self.teacher_photon_kdtree_workers = -1

        self.teacher_photon_fixed_radius_by_ch = None
        if estimator_mode == "fixed_radius":
            if fixed_radius_auto:
                auto_k = int(_cfg_value("photon_fixed_radius_auto_k", 100))
                auto_samples = int(_cfg_value("photon_fixed_radius_auto_samples", 8192))
                auto_quantile = float(_cfg_value("photon_fixed_radius_auto_quantile", 0.5))
                auto_hem_p = float(_cfg_value("photon_fixed_radius_auto_hemisphere_keep_prob", 0.5))
                auto_min = float(_cfg_value("photon_fixed_radius_auto_min", 1e-6))
                if auto_k <= 0:
                    raise ValueError("photon_fixed_radius_auto_k must be > 0.")
                if auto_samples <= 0:
                    raise ValueError("photon_fixed_radius_auto_samples must be > 0.")
                self.teacher_photon_fixed_radius_by_ch = _estimate_fixed_radius_auto_by_channel(
                    trees=trees,
                    photon_positions=positions_by_ch,
                    target_neighbors=auto_k,
                    sample_count=auto_samples,
                    quantile=auto_quantile,
                    use_hemisphere=self.teacher_photon_use_hemisphere,
                    hemisphere_keep_prob=auto_hem_p,
                    min_radius=auto_min,
                    workers=self.teacher_photon_kdtree_workers,
                )
            else:
                self.teacher_photon_fixed_radius_by_ch = [float(fixed_radius)] * 3

        print(
            "[TeacherPhoton] settings: "
            f"knn_k={self.teacher_photon_knn_k}, "
            f"search_k={self.teacher_photon_search_k}, "
            f"estimator={self.teacher_photon_estimator_mode}, "
            f"use_hemisphere={self.teacher_photon_use_hemisphere}, "
            f"allow_k_eff={self.teacher_photon_allow_k_eff}, "
            f"kdtree_workers={self.teacher_photon_kdtree_workers}"
        )
        if self.teacher_photon_estimator_mode == "fixed_radius":
            print(
                "[TeacherPhoton] fixed_radius: "
                f"R={self.teacher_photon_fixed_radius_by_ch[0]:.6g}, "
                f"G={self.teacher_photon_fixed_radius_by_ch[1]:.6g}, "
                f"B={self.teacher_photon_fixed_radius_by_ch[2]:.6g}"
            )

        self.teacher_mode = "photon"

    def _init_teacher_binning(self, experiment_dir: str) -> None:
        cfg_path = os.path.join(experiment_dir, "config.yaml")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"config.yaml not found in {experiment_dir}")
        cfg = load_yaml(cfg_path)
        args = CfgNamespace(cfg, cfg_path=cfg_path)
        args.cfg_path = cfg_path

        binning_dir = os.path.join(experiment_dir, "ckpts")
        search_dir = binning_dir if os.path.isdir(binning_dir) else experiment_dir
        binning_path = _select_latest_by_pattern(search_dir, "binning_px_epoch*.npz")
        self.teacher_binning_path = binning_path

        with np.load(binning_path) as binning_data:
            if "binning_counts" not in binning_data:
                raise RuntimeError("Binning file missing binning_counts.")
            binning_counts = binning_data["binning_counts"]
            if binning_counts.ndim != 3 or binning_counts.shape[-1] != 3:
                raise RuntimeError(f"Unexpected binning_counts shape: {binning_counts.shape}")

            bilinear_lookup = binning_data.get("binning_bilinear_lookup", True)
            if isinstance(bilinear_lookup, np.ndarray) and bilinear_lookup.size == 1:
                bilinear_lookup = bilinear_lookup.item()
            bilinear_lookup = bool(bilinear_lookup)

            atlas_path = None
            if "atlas_path" in binning_data:
                raw = binning_data["atlas_path"]
                if isinstance(raw, np.ndarray) and raw.size == 1:
                    raw = raw.item()
                if isinstance(raw, bytes):
                    atlas_path = raw.decode("utf-8")
                elif raw is not None:
                    atlas_path = str(raw)

            binning_width = None
            binning_height = None
            if "binning_width" in binning_data:
                raw = binning_data["binning_width"]
                if isinstance(raw, np.ndarray) and raw.size == 1:
                    raw = raw.item()
                try:
                    binning_width = int(raw)
                except (TypeError, ValueError):
                    binning_width = None
            if "binning_height" in binning_data:
                raw = binning_data["binning_height"]
                if isinstance(raw, np.ndarray) and raw.size == 1:
                    raw = raw.item()
                try:
                    binning_height = int(raw)
                except (TypeError, ValueError):
                    binning_height = None

        if binning_width is None or binning_height is None:
            binning_height, binning_width = binning_counts.shape[:2]

        xml_file = getattr(args, "xml_file", None)
        atlas_path_resolved = _resolve_atlas_path(atlas_path, binning_path=binning_path, xml_file=xml_file)
        atlas_data = load_atlas(atlas_path_resolved)
        if atlas_data.get("original_shape_sig") is None or atlas_data.get("original_prim_idx") is None:
            raise ValueError(
                "Atlas missing original_shape_sig/original_prim_idx; regenerate atlas with signature support."
            )

        renorm_atlas = bool(getattr(args, "binning_renormalize_atlas", True))
        uv_support_mask = None
        if renorm_atlas:
            try:
                uv_mask_np = build_uv_island_mask(
                    atlas_data["uvs"],
                    atlas_data["uv_faces"],
                    int(binning_width),
                    int(binning_height),
                )
                uv_support_mask = torch.from_numpy(uv_mask_np).to(device=self.device)
            except RuntimeError as exc:
                print(f"[Warning] {exc}. Continuing without atlas renormalization.")
                uv_support_mask = None

        binning_counts_t = torch.from_numpy(binning_counts).to(device=self.device, dtype=torch.float32)
        pdf_uv = _counts_to_pdf(binning_counts_t, support_mask=uv_support_mask)

        self.teacher_binning_pdf_uv = pdf_uv
        self.teacher_binning_bilinear_lookup = bilinear_lookup

        self.teacher_atlas_vertices = torch.from_numpy(atlas_data["vertices"]).to(device=self.device)
        self.teacher_atlas_faces = torch.from_numpy(atlas_data["faces"]).to(device=self.device)
        self.teacher_atlas_uvs = torch.from_numpy(atlas_data["uvs"]).to(device=self.device)
        self.teacher_atlas_uv_faces = torch.from_numpy(atlas_data["uv_faces"]).to(device=self.device)
        self.teacher_atlas_jacobians = torch.from_numpy(atlas_data["jacobians"]).to(device=self.device)

        self.teacher_scene_to_atlas_lookup, self._teacher_sig_to_row = build_scene_to_atlas_mapping_sig_tensors(
            original_shape_sig=atlas_data["original_shape_sig"],
            original_prim_idx=atlas_data["original_prim_idx"],
            device=self.device,
        )
        self.teacher_shape_sig_lut = None
        self._teacher_scene_ready = False

        self.teacher_mode = "binning"

    def _init_teacher_spatial(self) -> None:
        args = getattr(self, "teacher_nf_cfg", None)
        if args is None:
            self.teacher_shell_center = self.center
            self.teacher_shell_radius = None
            self.teacher_spatial_is_train = False
            print("[TeacherNF] Missing NF config; using runtime bbox/shell for conditioning.")
            return

        xml_file = getattr(args, "xml_file", None)
        if not xml_file:
            self.teacher_shell_center = self.center
            self.teacher_shell_radius = None
            self.teacher_spatial_is_train = False
            print("[TeacherNF] xml_file missing in NF config; using runtime bbox/shell for conditioning.")
            return

        nf_cfg_path = getattr(args, "cfg_path", None) or ""
        if not os.path.isabs(xml_file):
            xml_file = os.path.normpath(os.path.join(os.path.dirname(nf_cfg_path), str(xml_file)))

        try:
            sphere_center_base, sphere_radius_base = bounding_sphere_from_vertices(xml_file)
            if hasattr(args, "sphere_center") and getattr(args, "sphere_center"):
                sphere_center = np.array(getattr(args, "sphere_center"), dtype=np.float32)
            else:
                sphere_center = np.array(sphere_center_base, dtype=np.float32)

            if hasattr(args, "sphere_radius") and getattr(args, "sphere_radius"):
                sphere_radius = float(getattr(args, "sphere_radius"))
                multiplier = 1.0
            else:
                multiplier = float(getattr(args, "sphere_radius_multiplier", SPHERE_RADIUS_SHELL_MULTIPLIER))
                sphere_radius = float(sphere_radius_base) * multiplier

            self.teacher_shell_center = torch.from_numpy(sphere_center).to(self.device).unsqueeze(0)
            self.teacher_shell_radius = float(sphere_radius)
            self.teacher_spatial_is_train = True

            shell_bbox_min = sphere_center - sphere_radius
            shell_bbox_max = sphere_center + sphere_radius
            print(
                "[TeacherNF] spatial: "
                f"xml_file={xml_file}, "
                f"shell_center={sphere_center}, "
                f"shell_radius={sphere_radius:.6f}, "
                f"shell_bbox_min={shell_bbox_min}, "
                f"shell_bbox_max={shell_bbox_max}, "
                f"sphere_radius_multiplier={multiplier}"
            )
        except Exception as exc:
            self.teacher_shell_center = self.center
            self.teacher_shell_radius = None
            self.teacher_spatial_is_train = False
            print(f"[TeacherNF] Warning: failed to compute training-space bbox/shell ({exc}); using runtime values.")

    def _init_teacher_transform(self, props: mi.Properties) -> None:
        emitter_path = props.get("emitter_path", None)
        if not emitter_path:
            return
        normalize_mode = str(props.get("normalize_mode", "none"))
        scale_prop = props.get("emitter_scale", None)
        translate_prop = props.get("emitter_translate", None)

        if scale_prop is None:
            scale_vec = [1.0, 1.0, 1.0]
        elif hasattr(scale_prop, "x"):
            scale_vec = [float(scale_prop.x), float(scale_prop.y), float(scale_prop.z)]
        else:
            scale_vec = [float(v) for v in scale_prop]

        if translate_prop is None:
            translate_vec = [0.0, 0.0, 0.0]
        elif hasattr(translate_prop, "x"):
            translate_vec = [float(translate_prop.x), float(translate_prop.y), float(translate_prop.z)]
        else:
            translate_vec = [float(v) for v in translate_prop]

        try:
            ext_norm_mat = _compute_emitter_ext_norm_matrix(
                emitter_path,
                normalize_mode=normalize_mode,
                scale=scale_vec,
                translate=translate_vec,
            )
            inv_mat = np.linalg.inv(ext_norm_mat)
            linear = ext_norm_mat[:3, :3]
            normal_mat = np.linalg.inv(linear).T
        except Exception as exc:
            print(f"[Warn] Failed to compute teacher world->train transform: {exc}")
            self.teacher_world_to_train = None
            self.teacher_normal_to_train = None
            self.teacher_dir_to_train = None
            return

        self.teacher_world_to_train = torch.from_numpy(inv_mat.astype(np.float32)).to(self.device)
        self.teacher_normal_to_train = torch.from_numpy(normal_mat.astype(np.float32)).to(self.device)
        self.teacher_dir_to_train = self.teacher_world_to_train[:3, :3]

    def _map_positions_to_train(self, pos: torch.Tensor) -> torch.Tensor:
        if self.teacher_world_to_train is None:
            return pos
        ones = torch.ones((pos.shape[0], 1), device=pos.device, dtype=pos.dtype)
        pos_h = torch.cat([pos, ones], dim=-1)
        out = pos_h @ self.teacher_world_to_train.T
        return out[:, :3]

    def _map_normals_to_train(self, normals: torch.Tensor) -> torch.Tensor:
        if self.teacher_normal_to_train is None:
            return normals
        n = normals @ self.teacher_normal_to_train.T
        n = n / (torch.norm(n, dim=-1, keepdim=True) + 1e-12)
        return n

    def _map_dirs_to_train(self, dirs: torch.Tensor) -> torch.Tensor:
        if self.teacher_dir_to_train is None:
            return dirs
        d = dirs @ self.teacher_dir_to_train.T
        d = d / (torch.norm(d, dim=-1, keepdim=True) + 1e-12)
        return d

    def _shape_indices_from_si(self, si_like) -> torch.Tensor | None:
        if not self._scene_shapes:
            return None
        if not hasattr(si_like, "shape"):
            return None
        shape_idx_dr = dr.zeros(mi.UInt32, dr.width(si_like.p))
        for s_idx, shape in enumerate(self._scene_shapes):
            shape_idx_dr[si_like.shape == shape] = mi.UInt32(s_idx)
        return mi.Int32(shape_idx_dr).torch().to(self.device).long()

    def _compute_hemisphere_mask(self, si_like) -> np.ndarray | None:
        if si_like is None or not hasattr(si_like, "bsdf"):
            return None
        try:
            flags = si_like.bsdf().flags()
            two_sided = mi.has_flag(flags, mi.BSDFFlags.FrontSide) & mi.has_flag(flags, mi.BSDFFlags.BackSide)
            return ~np.array(two_sided, dtype=bool)
        except Exception:
            return None

    def _teacher_px_from_photon(
        self,
        intersection_pos: torch.Tensor,
        normals: torch.Tensor,
        *,
        si_like=None,
    ) -> torch.Tensor:
        n_valid = int(intersection_pos.shape[0])
        if n_valid == 0:
            return torch.zeros((0, 3), device=self.device, dtype=torch.float32)

        pos_train = self._map_positions_to_train(intersection_pos)
        nrm_train = self._map_normals_to_train(normals)

        pos_np = pos_train.detach().cpu().numpy().astype(np.float32)
        nrm_np = nrm_train.detach().cpu().numpy().astype(np.float32)

        hemisphere_mask = None
        if self.teacher_photon_use_hemisphere:
            hemisphere_mask = self._compute_hemisphere_mask(si_like)

        px_rgb = np.zeros((n_valid, 3), dtype=np.float32)
        for ch in range(3):
            total = self.teacher_photon_totals[ch]
            tree = self.teacher_photon_trees[ch]
            if total <= 0 or tree is None:
                continue
            fixed_radius_ch = None
            if self.teacher_photon_fixed_radius_by_ch is not None and ch < len(self.teacher_photon_fixed_radius_by_ch):
                fixed_radius_ch = float(self.teacher_photon_fixed_radius_by_ch[ch])
            px_vals = _estimate_px_batch(
                pos_np,
                nrm_np,
                tree,
                self.teacher_photon_dirs_by_ch[ch],
                total,
                self.teacher_photon_knn_k,
                self.teacher_photon_search_k,
                self.teacher_photon_use_hemisphere,
                hemisphere_mask,
                estimator_mode=self.teacher_photon_estimator_mode,
                fixed_radius=fixed_radius_ch,
                allow_k_eff=self.teacher_photon_allow_k_eff,
                workers=self.teacher_photon_kdtree_workers,
            )
            px_rgb[:, ch] = px_vals

        return torch.from_numpy(px_rgb).to(device=self.device, dtype=torch.float32)

    def _teacher_px_from_binning(
        self,
        intersection_pos: torch.Tensor,
        *,
        si_like,
    ) -> torch.Tensor:
        n_valid = int(intersection_pos.shape[0])
        px = torch.zeros((n_valid, 3), device=self.device, dtype=torch.float32)
        if n_valid == 0:
            return px
        if not self._teacher_scene_ready:
            raise RuntimeError("Teacher binning mapping not initialized.")
        prim_idx_dr = getattr(si_like, "prim_index", None)
        if prim_idx_dr is None:
            if not self._teacher_warned_missing_prim:
                print("[Warning] prim_index not available; binning p(x) will be zero for NEE samples.")
                self._teacher_warned_missing_prim = True
            return px
        shape_idx_t = self._shape_indices_from_si(si_like)
        if shape_idx_t is None:
            if not self._teacher_warned_missing_prim:
                print("[Warning] shape indices not available; binning p(x) will be zero for NEE samples.")
                self._teacher_warned_missing_prim = True
            return px

        prim_idx_t = mi.Int32(prim_idx_dr).torch().to(self.device).long()
        atlas_prim_idx, lookup_valid = translate_scene_to_atlas_indices(
            shape_idx=shape_idx_t,
            prim_idx=prim_idx_t,
            lookup_table=self.teacher_scene_to_atlas_lookup,
            shape_sig_lut=self.teacher_shape_sig_lut,
        )

        if not bool(lookup_valid.any()):
            return px

        valid_idx = torch.nonzero(lookup_valid, as_tuple=False).squeeze(1)
        pos_valid = self._map_positions_to_train(intersection_pos)[valid_idx]
        atlas_prim_valid = atlas_prim_idx[valid_idx]

        uv, valid_uv = map_positions_to_uv_atlas(
            pos_3d=pos_valid,
            prim_idx=atlas_prim_valid,
            atlas_vertices=self.teacher_atlas_vertices,
            atlas_faces=self.teacher_atlas_faces,
            atlas_uvs=self.teacher_atlas_uvs,
            atlas_uv_faces=self.teacher_atlas_uv_faces,
        )
        if not bool(valid_uv.any()):
            return px

        valid2_idx = valid_idx[valid_uv]
        uv = uv[valid_uv]
        atlas_prim_valid = atlas_prim_valid[valid_uv]

        if self.teacher_binning_bilinear_lookup:
            pdf = _lookup_pdf_uv_bilinear(uv, self.teacher_binning_pdf_uv)
        else:
            pdf = _lookup_pdf_uv(uv, self.teacher_binning_pdf_uv)
        jacobian = get_jacobian_for_triangles(atlas_prim_valid, self.teacher_atlas_jacobians).clamp(min=1e-12)
        pdf_3d = pdf / jacobian.unsqueeze(-1)
        px[valid2_idx] = pdf_3d
        return px

    def _teacher_hemisphere_prob(
        self,
        cond_base: torch.Tensor,
        hemisphere_idx: torch.Tensor,
    ) -> torch.Tensor:
        if self.teacher_hemisphere_net is None:
            raise RuntimeError("Hemisphere network is not initialized.")
        cond01 = torch.clamp((cond_base * 0.5) + 0.5, 0.0, 1.0)
        hem_idx = hemisphere_idx.long()

        if self.teacher_channel_conditioning:
            probs = []
            for ch in range(3):
                ch_vec = torch.full((cond01.shape[0], 1), float(ch), device=self.device, dtype=cond01.dtype)
                inp = torch.cat([cond01, ch_vec], dim=-1)
                logits = self.teacher_hemisphere_net(inp).squeeze(-1)
                p_align = torch.sigmoid(logits)
                p = torch.where(hem_idx == 0, p_align, 1.0 - p_align)
                probs.append(p)
            return torch.stack(probs, dim=-1)

        ch0 = torch.zeros((cond01.shape[0], 1), device=self.device, dtype=cond01.dtype)
        inp = torch.cat([cond01, ch0], dim=-1)
        logits = self.teacher_hemisphere_net(inp).squeeze(-1)
        p_align = torch.sigmoid(logits)
        p = torch.where(hem_idx == 0, p_align, 1.0 - p_align)
        return p.unsqueeze(-1).repeat(1, 3)

    @torch.no_grad()
    def evaluate_components(
        self,
        intersection_pos: torch.Tensor,
        world_dirs: torch.Tensor,
        normals: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        si_like=None,
        radius_compensation_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.teacher_model is None or self.teacher_mode is None:
            raise RuntimeError("Teacher evaluation requested but no teacher model is loaded.")
        n_valid = int(intersection_pos.shape[0])
        if n_valid == 0:
            zero = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            return zero, zero, zero, zero, zero

        unit_dir = world_dirs / (torch.norm(world_dirs, dim=-1, keepdim=True) + 1e-12)
        unit_nrm_world = normals / (torch.norm(normals, dim=-1, keepdim=True) + 1e-12)

        pos_use = self._map_positions_to_train(intersection_pos)
        unit_nrm = self._map_normals_to_train(unit_nrm_world)
        unit_dir = self._map_dirs_to_train(unit_dir)

        if self.teacher_spatial_is_train and self.teacher_shell_center is not None and self.teacher_shell_radius:
            bbox_min = self.teacher_shell_center - float(self.teacher_shell_radius)
            bbox_span = torch.full_like(bbox_min, float(self.teacher_shell_radius) * 2.0)
        else:
            bbox_min = self.bbox_min
            bbox_span = self.bbox_span

        pos_norm = (pos_use - bbox_min) / bbox_span
        pos_norm = torch.clamp(pos_norm, 0.0, 1.0) * 2.0 - 1.0

        def _build_cond_base(cond_dim: int) -> torch.Tensor:
            if int(cond_dim) == 3:
                return pos_norm
            if int(cond_dim) == 5:
                normal_uv = map_directions_to_2D_torch(
                    ray_dir=unit_nrm,
                    coords_dir="spherical_full",
                    is_dir_local=True,
                )
                return torch.cat([pos_norm, normal_uv], dim=-1)
            if int(cond_dim) == 6:
                return torch.cat([pos_norm, unit_nrm], dim=-1)
            raise ValueError(f"Unsupported condition_dim={cond_dim}; expected 3, 5, or 6.")

        cond_flow_base = _build_cond_base(self.teacher_condition_dim)
        cond_hem_base = cond_flow_base

        hem_idx = None
        if self.teacher_dual_disk_mode:
            dir_uv, hem_idx = map_directions_to_dual_disk_orthographic_torch(
                ray_dir_world=unit_dir,
                normal_world=unit_nrm,
            )
            if self.teacher_hemisphere_base_dim is None:
                raise RuntimeError("Missing teacher hemisphere base dimension in dual-disk mode.")
            cond_hem_base = _build_cond_base(int(self.teacher_hemisphere_base_dim))
        else:
            shell_center = self.teacher_shell_center if self.teacher_shell_center is not None else self.center
            dir_uv = map_world_dirs_to_uv_torch(
                ray_dir_world=unit_dir,
                coords_dir=self.teacher_coords_dir,
                dir_world_space=(self.teacher_dir_space == "world"),
                dir_frame_mode=self.teacher_dir_frame_mode,
                ray_pos_shell=pos_use,
                shell_center=shell_center,
                normal_world=unit_nrm,
            )

        eps01 = 1e-6
        dir_uv = torch.clamp(dir_uv, -1.0 + 2.0 * eps01, 1.0 - 2.0 * eps01)
        dir_uv01 = torch.clamp((dir_uv * 0.5) + 0.5, eps01, 1.0 - eps01)
        kdir = kdir_from_coords_torch(dir_uv, self.teacher_coords_dir)
        if self.teacher_dual_disk_mode:
            if hem_idx is None:
                raise RuntimeError("Missing hemisphere labels in dual-disk teacher evaluation.")
            if not self.teacher_hemisphere_conditioning:
                raise RuntimeError("dual_disk_orthographic requires hemisphere_conditioning=true.")
            cond_flow = torch.cat([cond_flow_base, hem_idx.to(dtype=cond_flow_base.dtype).unsqueeze(-1)], dim=-1)
        else:
            cond_flow = cond_flow_base

        if self.teacher_channel_conditioning:
            log_prob_list = []
            for ch in range(3):
                ch_vec = torch.full((cond_flow.shape[0], 1), float(ch), device=self.device, dtype=cond_flow.dtype)
                cond_ch = torch.cat([cond_flow, ch_vec], dim=-1)
                log_prob_list.append(
                    _log_prob_tiled(self.teacher_model, dir_uv01, cond_ch, self.teacher_eval_tile_size)
                )
            log_prob = torch.stack(log_prob_list, dim=-1)
            p_omega_given_x = log_prob.exp()
            p_w_given_x = log_prob.exp() / kdir.unsqueeze(-1)
        else:
            log_prob = _log_prob_tiled(self.teacher_model, dir_uv01, cond_flow, self.teacher_eval_tile_size)
            p_omega_given_x = log_prob.exp().unsqueeze(-1).repeat(1, 3)
            p_w_given_x = (log_prob.exp() / kdir).unsqueeze(-1).repeat(1, 3)

        if self.teacher_dual_disk_mode:
            if hem_idx is None:
                raise RuntimeError("Missing hemisphere labels in dual-disk teacher evaluation.")
            p_hem = self._teacher_hemisphere_prob(cond_hem_base, hem_idx)
            p_omega_given_x = p_omega_given_x * p_hem
            p_w_given_x = p_w_given_x * p_hem

        if self.teacher_mode == "photon":
            # _teacher_px_from_photon applies world->train normal mapping internally.
            px = self._teacher_px_from_photon(intersection_pos, unit_nrm_world, si_like=si_like)
        elif self.teacher_mode == "binning":
            px = self._teacher_px_from_binning(intersection_pos, si_like=si_like)
        else:
            raise ValueError(f"Unsupported teacher_mode '{self.teacher_mode}'")

        apply_cosine_correction = (not self.teacher_dual_disk_mode) and (self.teacher_dir_space == "world")
        if apply_cosine_correction:
            view_dir = -unit_dir
            cos_term = torch.sum(view_dir * unit_nrm, dim=-1).abs()
            cos_term = torch.clamp(cos_term, min=1e-6)
            inv_cos = 1.0 / cos_term.unsqueeze(-1)
        else:
            inv_cos = torch.ones((n_valid, 1), device=self.device, dtype=torch.float32)

        radiance = px * p_w_given_x * self.teacher_L_int.view(1, 3)
        radiance = radiance * inv_cos
        radiance = radiance * float(self.radiance_scale)
        if radius_compensation_override is None:
            radiance = radiance * float(self.radius_compensation)
        else:
            radius_comp_t = radius_compensation_override.to(device=self.device, dtype=radiance.dtype).reshape(-1)
            if int(radius_comp_t.shape[0]) == 1:
                radius_comp_t = radius_comp_t.expand(n_valid)
            elif int(radius_comp_t.shape[0]) != int(n_valid):
                raise ValueError(
                    "radius_compensation batch mismatch in TeacherRadianceEvaluator.evaluate_components: "
                    f"got {int(radius_comp_t.shape[0])}, expected {int(n_valid)}."
                )
            radiance = radiance * radius_comp_t.unsqueeze(-1)
        inv_cos_rgb = inv_cos.repeat(1, 3)

        radiance = torch.nan_to_num(radiance, nan=0.0, posinf=0.0, neginf=0.0)
        px = torch.nan_to_num(px, nan=0.0, posinf=0.0, neginf=0.0)
        p_omega_given_x = torch.nan_to_num(p_omega_given_x, nan=0.0, posinf=0.0, neginf=0.0)
        p_w_given_x = torch.nan_to_num(p_w_given_x, nan=0.0, posinf=0.0, neginf=0.0)
        inv_cos_rgb = torch.nan_to_num(inv_cos_rgb, nan=0.0, posinf=0.0, neginf=0.0)
        return radiance, px, p_omega_given_x, p_w_given_x, inv_cos_rgb

    @torch.no_grad()
    def evaluate_radiance(
        self,
        intersection_pos: torch.Tensor,
        world_dirs: torch.Tensor,
        normals: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        si_like=None,
        radius_compensation_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        radiance, px, p_omega_given_x, p_w_given_x, inv_cos_rgb = self.evaluate_components(
            intersection_pos,
            world_dirs,
            normals,
            active_mask=active_mask,
            si_like=si_like,
            radius_compensation_override=radius_compensation_override,
        )
        mode = self.teacher_component_output_mode
        if mode == "px":
            return px
        if mode == "pw":
            return p_omega_given_x
        if mode == "pwk":
            return p_w_given_x
        if mode == "invcos":
            return inv_cos_rgb
        return radiance
