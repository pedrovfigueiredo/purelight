from __future__ import annotations

import drjit as dr
import mitsuba as mi
import numpy as np
import os
import time
import torch

from drjit.cuda.ad import Array3f

from .configs import (
    parse_integrator_init_config,
    resolve_student_runtime_from_checkpoint,
    resolve_student_runtime_without_checkpoint,
)
from .evaluators import (
    LearnedDirectionImportanceSampler,
    StudentRadianceEvaluator,
    TeacherRadianceEvaluator,
)
from .model_io import (
    SPHERE_RADIUS_SHELL_MULTIPLIER,
    _is_ncl_appearance_arch,
    _load_distilled_checkpoint,
    find_emitter_by_id,
    mis_weight,
)
from utils.importance_sampling_sphcap import cap_uv_to_dir, theta_c_from_point
from utils.utils import compute_ray_sphere_intersection_torch

mi.set_variant("cuda_ad_rgb")


def _env_flag(name: str) -> bool:
    val = str(os.environ.get(name, "")).strip().lower()
    return val in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or str(val).strip() == "":
        return int(default)
    try:
        return int(val)
    except (TypeError, ValueError):
        return int(default)


def _parse_vec3_prop(value, *, name: str) -> tuple[float, float, float]:
    if value is None:
        raise ValueError(f"Missing required property '{name}'.")
    if hasattr(value, "x"):
        return (float(value.x), float(value.y), float(value.z))
    try:
        vals = tuple(float(v) for v in value)
    except TypeError as exc:
        raise ValueError(f"Property '{name}' must be a 3D vector.") from exc
    if len(vals) != 3:
        raise ValueError(f"Property '{name}' must have exactly 3 values.")
    return vals


def _parse_scalar_float(value, *, name: str, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise ValueError(f"Missing required property '{name}'.")
        return float(default)
    try:
        return float(value)
    except TypeError:
        arr = np.array(value)
        if arr.size == 0:
            if default is None:
                raise ValueError(f"Property '{name}' could not be converted to float.")
            return float(default)
        return float(arr.reshape(-1)[0])


def _torch_scalar_to_dr(values: torch.Tensor) -> mi.Float:
    values = values.reshape(-1, 1)
    packed = torch.cat([values, values, values], dim=1)
    return Array3f(packed.swapaxes(0, 1)).x


class CustomPath(mi.SamplingIntegrator):
    DIRECTIONAL_IS_MODES = {"learned", "uniform_hem", "uniform_sphcap"}
    BIASED_RGB_DISCRETE_ESTIMATORS = {
        "biased",
        "biased_bsdf_weighted",
        "biased_luminance",
        "biased_luminance_cosweighted",
        "biased_oneMCch",
        "biased_oneMCch_lum",
    }
    ONE_MC_CHANNEL_LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)
    BSDF_WEIGHTED_BIASED_RGB_DISCRETE_ESTIMATORS = {"biased_bsdf_weighted"}
    COS_WEIGHTED_BIASED_RGB_DISCRETE_ESTIMATORS = {"biased_luminance_cosweighted"}
    TEACHER_COMPONENT_AOV_NAMES = (
        "teacher_px.R",
        "teacher_px.G",
        "teacher_px.B",
        "teacher_pomega.R",
        "teacher_pomega.G",
        "teacher_pomega.B",
        "teacher_pomega_over_kdir.R",
        "teacher_pomega_over_kdir.G",
        "teacher_pomega_over_kdir.B",
        "teacher_invcos.R",
        "teacher_invcos.G",
        "teacher_invcos.B",
    )

    def __init__(self, props: mi.Properties) -> None:
        init_cfg = parse_integrator_init_config(props)
        self.device = torch.device("cuda:0")

        # These optional teacher-transform props may be provided by the CLI even
        # when teacher evaluators are disabled (e.g., distilled checkpoint mode).
        # Touch them unconditionally so Mitsuba doesn't flag them as unreferenced.
        props.get("normalize_mode", None)
        props.get("emitter_scale", None)
        props.get("emitter_translate", None)
        props.get("emitter_path", None)
        props.get("sphere_shell_mode", None)
        props.get("geometry_cull", None)
        props.get("teacher_hemisphere_tcnn_config_path", None)
        props.get("photon_knn_k", None)
        props.get("photon_knn_search_k", None)
        props.get("photon_use_hemisphere_filter", None)
        props.get("photon_two_sided_emitters", None)
        props.get("photon_allow_k_eff", None)
        props.get("photon_kdtree_workers", None)
        props.get("photon_px_estimator", None)
        props.get("photon_fixed_radius", None)
        props.get("photon_fixed_radius_auto_k", None)
        props.get("photon_fixed_radius_auto_samples", None)
        props.get("photon_fixed_radius_auto_quantile", None)
        props.get("photon_fixed_radius_auto_hemisphere_keep_prob", None)
        props.get("photon_fixed_radius_auto_min", None)
        props.get("first_hit_mode", None)
        props.get("first_hit_anchor_point", None)
        props.get("first_hit_anchor_normal", None)
        props.get("first_hit_target", None)
        props.get("first_hit_ray_epsilon", None)

        self.max_depth = int(init_cfg.core.max_depth)
        self.rr_depth = int(init_cfg.core.rr_depth)
        self.emitter_id = str(init_cfg.core.emitter_id)
        self.radiance_scale = float(init_cfg.core.radiance_scale)
        self.radius_compensation = float(init_cfg.core.radius_compensation)
        self.max_batch = int(init_cfg.core.max_batch)
        self.is_max_batch = int(init_cfg.core.is_max_batch) if init_cfg.core.is_max_batch is not None else self.max_batch
        self.collect_query_stats = bool(init_cfg.core.collect_query_stats)
        self.importance_sampling_mode = str(init_cfg.core.importance_sampling_mode)
        self.importance_sampling_ckpt_path = str(init_cfg.core.importance_sampling_ckpt_path)
        self.importance_sampling_ckpt_state = str(init_cfg.core.importance_sampling_ckpt_state)
        self.importance_sampling_rgb_estimator = str(init_cfg.core.importance_sampling_rgb_estimator)
        self.biased_grid_lookup_mode = str(init_cfg.core.biased_grid_lookup_mode)
        self.biased_bsdf_eval_mode = str(init_cfg.core.biased_bsdf_eval_mode)
        self.nee_contribution_clamp = float(init_cfg.core.nee_contribution_clamp)
        self.emitter_radius = float(init_cfg.core.emitter_radius)
        self.max_distance_ratio = float(init_cfg.core.max_distance_ratio)
        self.max_distance = self.max_distance_ratio * (2.0 * self.emitter_radius)
        self.importance_sampler = None
        self._custom_shape_ptr = None
        self._warned_invalid_eval_points = False
        self._warned_is_hoist_budget = False
        self._warned_geometry_cull_shell_miss = False
        self._debug_depth_stats = bool(os.environ.get("LUMINAIRE_DEBUG_DEPTH", ""))
        self._timing_summary_enabled = _env_flag("LUMINAIRE_TIMING_SUMMARY")
        self._timing_stages_enabled = _env_flag("LUMINAIRE_TIMING_STAGES")
        self._timing_bridges_enabled = _env_flag("LUMINAIRE_TIMING_BRIDGES")
        self._bridge_stats = {
            "safe_compress_calls": 0,
            "safe_compress_lanes": 0,
            "torch_bridge_calls": 0,
            "torch_bridge_lanes": 0,
            "is_model_calls": 0,
            "is_model_rows": 0,
            "biased_rgb_map_bytes": 0,
            "emitter_eval_calls": 0,
        }
        self._timing_custom_stages = {
            "ray_intersect": [0, 0.0],
            "sample_emitter": [0, 0.0],
            "bsdf_eval_pdf_sample": [0, 0.0],
            "pdf_emitter_direction": [0, 0.0],
            "bsdf_hit_emitter_eval": [0, 0.0],
            "biased_cache_build": [0, 0.0],
            "custom_directional_path": [0, 0.0],
        }
        self.debug_mode = str(props.get("debug_mode", "none") or "none").strip().lower()
        if self.debug_mode in {"", "default", "off", "false", "0"}:
            self.debug_mode = "none"
        if self.debug_mode not in {"none", "nee-only"}:
            raise ValueError("Unsupported debug_mode '{}'. Expected one of {{'none', 'nee-only'}}.".format(self.debug_mode))

        self.distilled_ckpt_path = str(init_cfg.student.distilled_ckpt_path)
        self.tcnn_config_path = init_cfg.student.tcnn_config_path
        self.net = None
        meta = {}

        self.output_teacher_components = bool(init_cfg.teacher.output_components)
        self.teacher_component_output_mode = str(init_cfg.teacher.component_output_mode)
        self.teacher_nf_experiment_dir = str(init_cfg.teacher.nf_experiment_dir)
        self.teacher_photon_experiment_dir = str(init_cfg.teacher.photon_experiment_dir)
        self.teacher_binning_experiment_dir = str(init_cfg.teacher.binning_experiment_dir)
        self.teacher_eval_tile_size = int(init_cfg.teacher.eval_tile_size)
        self.first_hit_mode = bool(props.get("first_hit_mode", False))
        self.first_hit_anchor_point = None
        self.first_hit_anchor_normal = None
        self.first_hit_target = None
        self.first_hit_ray_epsilon = _parse_scalar_float(
            props.get("first_hit_ray_epsilon", 1e-4),
            name="first_hit_ray_epsilon",
            default=1e-4,
        )
        if self.first_hit_ray_epsilon <= 0.0:
            self.first_hit_ray_epsilon = 1e-4
        if self.first_hit_mode:
            anchor_point = _parse_vec3_prop(props.get("first_hit_anchor_point", None), name="first_hit_anchor_point")
            anchor_normal = _parse_vec3_prop(props.get("first_hit_anchor_normal", None), name="first_hit_anchor_normal")
            anchor_target = _parse_vec3_prop(props.get("first_hit_target", None), name="first_hit_target")

            self.first_hit_anchor_point = mi.Point3f(*anchor_point)
            n = mi.Vector3f(*anchor_normal)
            n_norm = dr.norm(n)
            n_norm_val = _parse_scalar_float(n_norm, name="first_hit_anchor_normal_norm", default=0.0)
            if n_norm_val <= 0.0:
                raise ValueError("first_hit_anchor_normal must be non-zero.")
            self.first_hit_anchor_normal = n / n_norm
            self.first_hit_target = mi.Point3f(*anchor_target)
            print(
                "[FirstHit] enabled: point={} normal={} target={} eps={:.6g}".format(
                    anchor_point,
                    anchor_normal,
                    anchor_target,
                    self.first_hit_ray_epsilon,
                )
            )

        student_overrides = init_cfg.student.overrides
        if self.distilled_ckpt_path:
            student_arch_req = None if student_overrides.arch == "auto" else student_overrides.arch
            tcnn_mode_req = None if student_overrides.tcnn_input_mode == "auto" else student_overrides.tcnn_input_mode
            self.net, meta, student_info = _load_distilled_checkpoint(
                self.distilled_ckpt_path,
                self.device,
                tcnn_config_path=self.tcnn_config_path,
                student_arch=student_arch_req,
                tcnn_input_mode=tcnn_mode_req,
                tcnn_input_dim=student_overrides.tcnn_input_dim,
                encoding=student_overrides.encoding,
                n_levels=student_overrides.n_levels,
                n_features=student_overrides.n_features,
                pos_octaves=student_overrides.pos_octaves,
                dir_octaves=student_overrides.dir_octaves,
                hidden_dim=student_overrides.hidden_dim,
                n_layers=student_overrides.n_layers,
                normal_conditioning_mode=student_overrides.normal_conditioning_mode,
            )
            student_runtime = resolve_student_runtime_from_checkpoint(
                init_cfg.student,
                meta=meta,
                student_info=student_info,
            )
            if student_runtime.dir_space_mismatch_with_meta:
                print(
                    "[Warn] dir_space={space} differs from checkpoint meta dir_space={meta_space}.".format(
                        space=student_runtime.dir_space,
                        meta_space=student_runtime.meta_dir_space,
                    )
                )
            if student_runtime.dir_frame_mode_mismatch_with_meta:
                print(
                    "[Warn] dir_frame_mode={mode} differs from checkpoint meta dir_frame_mode={meta_mode}.".format(
                        mode=student_runtime.dir_frame_mode,
                        meta_mode=student_runtime.meta_dir_frame_mode,
                    )
                )
        else:
            student_runtime = resolve_student_runtime_without_checkpoint(init_cfg.student)

        self.coords_dir = str(student_runtime.coords_dir)
        self.dir_space = str(student_runtime.dir_space)
        self.dir_frame_mode = str(student_runtime.dir_frame_mode)
        self.student_arch = str(student_runtime.arch)
        self.sphere_shell_mode = bool(props.get("sphere_shell_mode", False))
        self.geometry_cull = bool(props.get("geometry_cull", False))
        if _is_ncl_appearance_arch(self.student_arch) and not self.sphere_shell_mode:
            raise ValueError(
                "NCL appearance checkpoints require --sphere_shell_mode because they are trained on sphere-shell data."
            )
        runtime_emitter_path = str(props.get("emitter_path", "") or "")
        if self.geometry_cull:
            if not self.sphere_shell_mode:
                raise ValueError("geometry_cull requires sphere_shell_mode.")
            if not runtime_emitter_path:
                raise ValueError("geometry_cull requires emitter_path so the runtime geometry can be loaded.")
            if not _is_ncl_appearance_arch(self.student_arch):
                raise ValueError(
                    "geometry_cull currently supports only NCL sphere-shell appearance models "
                    "(student_arch='ncl_appearance' or 'paper_mlp')."
                )
        self.student_normal_conditioning_mode = str(student_runtime.normal_conditioning_mode)
        self.student_tcnn_input_mode = str(student_runtime.tcnn_input_mode)
        self.student_tcnn_input_dim = student_runtime.tcnn_input_dim
        self.student_encoding = student_runtime.encoding

        if self.distilled_ckpt_path:
            if self.student_arch == "tcnn":
                print(
                    "[Distilled] ckpt={ckpt} arch={arch} coords_dir={coords} dir_space={space} "
                    "dir_frame_mode={frame} tcnn_input_mode={mode} tcnn_input_dim={dim}".format(
                        ckpt=self.distilled_ckpt_path,
                        arch=self.student_arch,
                        coords=self.coords_dir,
                        space=self.dir_space,
                        frame=self.dir_frame_mode,
                        mode=self.student_tcnn_input_mode,
                        dim=self.student_tcnn_input_dim,
                    )
                )
            else:
                print(
                    "[Distilled] ckpt={ckpt} arch={arch} coords_dir={coords} dir_space={space} "
                    "dir_frame_mode={frame} encoding={enc} normal_conditioning_mode={normal_mode}".format(
                        ckpt=self.distilled_ckpt_path,
                        arch=self.student_arch,
                        coords=self.coords_dir,
                        space=self.dir_space,
                        frame=self.dir_frame_mode,
                        enc=self.student_encoding,
                        normal_mode=self.student_normal_conditioning_mode,
                    )
                )

        self.center = torch.tensor(init_cfg.core.center, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.center_vec = (
            float(init_cfg.core.center[0]),
            float(init_cfg.core.center[1]),
            float(init_cfg.core.center[2]),
        )
        self.bbox_min = torch.tensor(init_cfg.core.bbox_min, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.bbox_span = torch.tensor(init_cfg.core.bbox_span, dtype=torch.float32, device=self.device).unsqueeze(0)
        if init_cfg.core.bbox_was_provided:
            print(f"bbox_min={self.bbox_min}, bbox_span={self.bbox_span}")

        # Cache bbox limits as Python floats for DrJit-space checks.
        _bmin_cpu = torch.tensor(init_cfg.core.bbox_min, dtype=torch.float32)
        _bmax_cpu = _bmin_cpu + torch.tensor(init_cfg.core.bbox_span, dtype=torch.float32)
        self._drjit_bbox_min = (float(_bmin_cpu[0].item()), float(_bmin_cpu[1].item()), float(_bmin_cpu[2].item()))
        self._drjit_bbox_max = (float(_bmax_cpu[0].item()), float(_bmax_cpu[1].item()), float(_bmax_cpu[2].item()))

        # Multi-instance state. For N=1 the per-instance arrays mirror the scalar fields above;
        # downstream helpers fast-path on `self._n_custom <= 1` and use the scalar values.
        self._n_custom = int(init_cfg.core.n_instances)
        self.emitter_ids: list[str] = list(init_cfg.core.emitter_ids)
        instance_centers_np = np.asarray(init_cfg.core.instance_centers, dtype=np.float32).reshape(-1, 3)
        instance_bbox_mins_np = np.asarray(init_cfg.core.instance_bbox_mins, dtype=np.float32).reshape(-1, 3)
        instance_bbox_spans_np = np.asarray(init_cfg.core.instance_bbox_spans, dtype=np.float32).reshape(-1, 3)
        instance_radii_np = np.asarray(init_cfg.core.instance_emitter_radii, dtype=np.float32).reshape(-1)
        instance_radcomps_np = np.asarray(init_cfg.core.instance_radius_compensations, dtype=np.float32).reshape(-1)
        self._instance_centers_t = torch.from_numpy(instance_centers_np).to(self.device)
        self._instance_bbox_mins_t = torch.from_numpy(instance_bbox_mins_np).to(self.device)
        self._instance_bbox_spans_t = torch.from_numpy(instance_bbox_spans_np).to(self.device)
        self._instance_emitter_radii_t = torch.from_numpy(instance_radii_np).to(self.device)
        self._instance_radius_compensations_t = torch.from_numpy(instance_radcomps_np).to(self.device)
        self._instance_centers_dr = mi.Point3f(
            mi.Float(instance_centers_np[:, 0].tolist()),
            mi.Float(instance_centers_np[:, 1].tolist()),
            mi.Float(instance_centers_np[:, 2].tolist()),
        )
        self._instance_bbox_mins_dr = mi.Point3f(
            mi.Float(instance_bbox_mins_np[:, 0].tolist()),
            mi.Float(instance_bbox_mins_np[:, 1].tolist()),
            mi.Float(instance_bbox_mins_np[:, 2].tolist()),
        )
        self._instance_bbox_spans_dr = mi.Vector3f(
            mi.Float(instance_bbox_spans_np[:, 0].tolist()),
            mi.Float(instance_bbox_spans_np[:, 1].tolist()),
            mi.Float(instance_bbox_spans_np[:, 2].tolist()),
        )
        self._instance_emitter_radii_dr = mi.Float(instance_radii_np.tolist())
        self._custom_shape_ptrs_list: list = []
        self._custom_emitter_ptrs_list: list = []
        if self.geometry_cull and self._n_custom != 1:
            raise ValueError(
                f"geometry_cull currently supports only single-instance luminaires (got n_instances={self._n_custom})."
            )

        if _is_ncl_appearance_arch(self.student_arch):
            print("[NCL] using runtime sphere-shell hit positions and runtime shell normalization.")

        # Conservative enclosing sphere/bbox covering all instances (used by support/skip helpers).
        if self._n_custom > 1:
            support_radii_np = instance_radii_np * float(SPHERE_RADIUS_SHELL_MULTIPLIER)
            centroid_np = instance_centers_np.mean(axis=0)
            dist_to_centroid = np.linalg.norm(instance_centers_np - centroid_np, axis=1)
            enclosing_support_radius = float((dist_to_centroid + support_radii_np).max())
            bmin_union = instance_bbox_mins_np.min(axis=0)
            bmax_union = (instance_bbox_mins_np + instance_bbox_spans_np).max(axis=0)
            self._enclosing_center_vec = (float(centroid_np[0]), float(centroid_np[1]), float(centroid_np[2]))
            self._enclosing_support_radius = enclosing_support_radius
            self._enclosing_bbox_min = (float(bmin_union[0]), float(bmin_union[1]), float(bmin_union[2]))
            self._enclosing_bbox_max = (float(bmax_union[0]), float(bmax_union[1]), float(bmax_union[2]))
            print(f"[MultiInstance] enabled: n_instances={self._n_custom} emitter_ids={self.emitter_ids}")
        else:
            self._enclosing_center_vec = self.center_vec
            self._enclosing_support_radius = float(self.emitter_radius) * float(SPHERE_RADIUS_SHELL_MULTIPLIER)
            self._enclosing_bbox_min = self._drjit_bbox_min
            self._enclosing_bbox_max = self._drjit_bbox_max

        self.student_evaluator = StudentRadianceEvaluator(
            net=self.net,
            device=self.device,
            max_batch=self.max_batch,
            center=self.center,
            emitter_radius=self.emitter_radius,
            bbox_min=self.bbox_min,
            bbox_span=self.bbox_span,
            student_arch=self.student_arch,
            student_normal_conditioning_mode=self.student_normal_conditioning_mode,
            student_tcnn_input_mode=self.student_tcnn_input_mode,
            radiance_scale=self.radiance_scale,
            radius_compensation=self.radius_compensation,
            collect_query_stats=self.collect_query_stats,
            timing_enabled=self._timing_summary_enabled,
        )

        self.teacher_evaluator = TeacherRadianceEvaluator(
            device=self.device,
            max_batch=self.max_batch,
            center=self.center,
            bbox_min=self.bbox_min,
            bbox_span=self.bbox_span,
            radiance_scale=self.radiance_scale,
            radius_compensation=self.radius_compensation,
            component_output_mode=self.teacher_component_output_mode,
        )
        self.importance_sampling_mode = self._resolve_importance_sampling_mode(self.importance_sampling_mode)
        if self.importance_sampling_mode == "learned":
            self.importance_sampler = LearnedDirectionImportanceSampler(
                ckpt_path=self.importance_sampling_ckpt_path,
                device=self.device,
                max_batch=self.max_batch,
                is_max_batch=self.is_max_batch,
                collect_query_stats=self.collect_query_stats,
                timing_enabled=self._timing_summary_enabled,
                timing_stages_enabled=self._timing_stages_enabled,
                ckpt_state=self.importance_sampling_ckpt_state,
            )
            try:
                self.importance_sampler.log_runtime_alignment(
                    runtime_emitter_path=str(props.get("emitter_path", "") or ""),
                    runtime_distilled_ckpt_path=self.distilled_ckpt_path,
                    runtime_max_distance_ratio=self.max_distance_ratio,
                    runtime_emitter_radius=self.emitter_radius,
                    runtime_distill_coords_dir=self.coords_dir,
                    runtime_distill_dir_space=self.dir_space,
                )
            except Exception as exc:
                print(f"[ImportanceSampling][Warn] Failed to compute runtime alignment diagnostics: {exc}")
            print(
                "[ImportanceSampling] ckpt={ckpt} emitter_radius={radius:.6g} max_distance={max_dist:.6g} is_max_batch={is_max_batch}".format(
                    ckpt=self.importance_sampling_ckpt_path,
                    radius=self.emitter_radius,
                    max_dist=self.max_distance,
                    is_max_batch=self.is_max_batch,
                )
            )
            if self.importance_sampler.is_rgb_discrete_model():
                print(
                    "[ImportanceSampling] discrete_rgb_estimator={mode} target_space={target}".format(
                        mode=self.importance_sampling_rgb_estimator,
                        target=self.importance_sampler.discrete_color_target_space,
                    )
                )
            if self.importance_sampling_rgb_estimator in self.BIASED_RGB_DISCRETE_ESTIMATORS:
                print(
                    "[ImportanceSampling] biased_grid_lookup_mode={mode}".format(
                        mode=self.biased_grid_lookup_mode,
                    )
                )
                print(
                    "[ImportanceSampling] biased_bsdf_eval_mode={mode}".format(
                        mode=self.biased_bsdf_eval_mode,
                    )
                )
                if not self.importance_sampler.is_rgb_discrete_model():
                    raise ValueError(
                        f"importance_sampling_rgb_estimator='{self.importance_sampling_rgb_estimator}' requires an RGB discrete "
                        "importance-sampling checkpoint."
                    )
                proposal_domain = str(self.importance_sampler.proposal_domain)
                target_space = str(getattr(self.importance_sampler, "discrete_color_target_space", ""))
                valid_combos = {
                    ("sphcap", "pure_radiance_uv_grid"),
                    ("perspective", "pure_radiance_perspective_square_grid"),
                }
                if (proposal_domain, target_space) not in valid_combos:
                    raise ValueError(
                        f"importance_sampling_rgb_estimator='{self.importance_sampling_rgb_estimator}' "
                        f"supports (proposal_domain, target_space) in {valid_combos}; "
                        f"got ({proposal_domain!r}, {target_space!r})."
                    )
        elif self.importance_sampling_ckpt_path:
            print(
                "[ImportanceSampling] mode={mode}; ignoring ckpt={ckpt}".format(
                    mode=self.importance_sampling_mode,
                    ckpt=self.importance_sampling_ckpt_path,
                )
            )
        else:
            print(f"[ImportanceSampling] mode={self.importance_sampling_mode}")
        if self.nee_contribution_clamp > 0.0:
            print(
                "[ImportanceSampling] NEE contribution clamp enabled: max_contrib={:.6g}".format(
                    self.nee_contribution_clamp
                )
            )
        if self._uses_biased_rgb_discrete_estimator() and bool(self.output_teacher_components):
            raise ValueError(
                f"importance_sampling_rgb_estimator='{self.importance_sampling_rgb_estimator}' is not supported with "
                "output_teacher_components=true for RGB discrete checkpoints."
            )
        if self.biased_grid_lookup_mode == "bilinear" and not self._uses_biased_rgb_discrete_estimator():
            print(
                "[ImportanceSampling][Warn] biased_grid_lookup_mode='bilinear' has no effect when "
                f"importance_sampling_rgb_estimator='{self.importance_sampling_rgb_estimator}'."
            )
        if self.biased_bsdf_eval_mode == "biased" and not self._uses_biased_rgb_discrete_estimator():
            print(
                f"[ImportanceSampling][Warn] biased_bsdf_eval_mode='{self.biased_bsdf_eval_mode}' has no effect when "
                f"importance_sampling_rgb_estimator='{self.importance_sampling_rgb_estimator}'."
            )
        if not self.distilled_ckpt_path:
            if self.teacher_nf_experiment_dir or self.teacher_photon_experiment_dir or self.teacher_binning_experiment_dir:
                self.teacher_evaluator.configure(
                    props,
                    teacher_nf_experiment_dir=self.teacher_nf_experiment_dir,
                    teacher_photon_experiment_dir=self.teacher_photon_experiment_dir,
                    teacher_binning_experiment_dir=self.teacher_binning_experiment_dir,
                    teacher_eval_tile_size=self.teacher_eval_tile_size,
                )

        super().__init__(props)

    def _has_learned_emission(self) -> bool:
        return self.student_evaluator.is_enabled() or self.teacher_evaluator.is_enabled()

    def _resolve_importance_sampling_mode(self, requested_mode: str) -> str:
        mode = str(requested_mode or "auto").strip().lower()
        if mode == "auto":
            mode = "learned" if self.importance_sampling_ckpt_path else "uniform_area"
        if mode == "learned" and not self.importance_sampling_ckpt_path:
            raise ValueError(
                "importance_sampling_mode='learned' requires importance_sampling_ckpt_path."
            )
        if mode not in {"learned", "uniform_area", "uniform_hem", "uniform_sphcap"}:
            raise ValueError(
                f"Unsupported resolved importance_sampling_mode '{mode}'."
            )
        return mode

    def _has_learned_importance_sampling(self) -> bool:
        return (self.importance_sampling_mode == "learned") and (self.importance_sampler is not None)

    def _has_directional_importance_sampling(self) -> bool:
        return self.importance_sampling_mode in self.DIRECTIONAL_IS_MODES

    def _uses_custom_directional_proposal(self) -> bool:
        return self._has_directional_importance_sampling() and (
            self._has_learned_emission() or self._uses_biased_rgb_discrete_estimator()
        )

    def _uses_biased_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator in self.BIASED_RGB_DISCRETE_ESTIMATORS)
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _uses_biased_bsdf_hit_estimator(self) -> bool:
        return (
            self.biased_bsdf_eval_mode == "biased"
            and self._uses_biased_rgb_discrete_estimator()
        )

    def _uses_canonical_biased_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator == "biased")
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _uses_bsdf_weighted_biased_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator in self.BSDF_WEIGHTED_BIASED_RGB_DISCRETE_ESTIMATORS)
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _uses_biased_luminance_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator in {"biased_luminance", "biased_luminance_cosweighted"})
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _uses_cos_weighted_biased_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator in self.COS_WEIGHTED_BIASED_RGB_DISCRETE_ESTIMATORS)
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _uses_one_mc_channel_biased_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator in {"biased_oneMCch", "biased_oneMCch_lum"})
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _uses_luminance_one_mc_channel_biased_rgb_discrete_estimator(self) -> bool:
        return (
            self._has_learned_importance_sampling()
            and (self.importance_sampling_rgb_estimator == "biased_oneMCch_lum")
            and self.importance_sampler.is_rgb_discrete_model()
        )

    def _biased_rgb_radiance_scale(self) -> float:
        return float(self.radiance_scale * self.radius_compensation)

    def _gather_radius_compensation_torch(self, instance_idx_t: torch.Tensor | None, *, n: int, dtype: torch.dtype) -> torch.Tensor:
        if instance_idx_t is not None and self._n_custom > 1:
            safe_idx = instance_idx_t.clamp(min=0, max=self._n_custom - 1).long()
            return self._instance_radius_compensations_t[safe_idx].to(device=self.device, dtype=dtype)
        return torch.full((n,), float(self.radius_compensation), device=self.device, dtype=dtype)

    def _biased_rgb_radiance_scale_torch(
        self,
        *,
        n: int,
        dtype: torch.dtype,
        instance_idx_t: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if radius_compensation_t_override is None:
            radius_comp_t = self._gather_radius_compensation_torch(instance_idx_t, n=n, dtype=dtype)
        elif isinstance(radius_compensation_t_override, torch.Tensor):
            radius_comp_t = radius_compensation_t_override.to(device=self.device, dtype=dtype).reshape(-1)
            if int(radius_comp_t.shape[0]) == 1:
                radius_comp_t = radius_comp_t.expand(n)
            elif int(radius_comp_t.shape[0]) != int(n):
                raise ValueError(
                    "radius_compensation batch mismatch in _biased_rgb_radiance_scale_torch: "
                    f"got {int(radius_comp_t.shape[0])}, expected {int(n)}."
                )
        else:
            radius_comp_t = torch.full((n,), float(radius_compensation_t_override), device=self.device, dtype=dtype)
        return radius_comp_t * float(self.radiance_scale)

    def _apply_biased_rgb_runtime_scale(
        self,
        cell_rgb_t: torch.Tensor,
        *,
        instance_idx_t: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if cell_rgb_t.numel() == 0:
            return cell_rgb_t
        scale_t = self._biased_rgb_radiance_scale_torch(
            n=int(cell_rgb_t.shape[0]),
            dtype=cell_rgb_t.dtype,
            instance_idx_t=instance_idx_t,
            radius_compensation_t_override=radius_compensation_t_override,
        )
        return cell_rgb_t * scale_t.unsqueeze(-1)

    def _apply_biased_luminance_rgb_estimator(self, cell_rgb_t: torch.Tensor) -> torch.Tensor:
        if not self._uses_biased_luminance_rgb_discrete_estimator():
            return cell_rgb_t
        lum_t = self.importance_sampler._map_luminance(cell_rgb_t).reshape(-1, 1)
        return lum_t.expand(-1, 3).contiguous()

    def _normalize_one_mc_channel_idx(
        self,
        channel_idx_t: torch.Tensor | None,
        n: int,
        *,
        context: str,
    ) -> torch.Tensor:
        if channel_idx_t is None:
            raise RuntimeError(f"{context} requires biased_oneMCch channel indices.")
        out = channel_idx_t.to(device=self.device, dtype=torch.long).reshape(-1)
        if int(out.shape[0]) != int(n):
            raise ValueError(
                f"{context} channel index length mismatch: got {int(out.shape[0])}, expected {int(n)}."
            )
        return out.clamp(0, 2)

    def _gather_one_mc_channel_idx(
        self,
        channel_idx_t: torch.Tensor | None,
        idx: mi.UInt32,
        *,
        context: str,
    ) -> torch.Tensor:
        if channel_idx_t is None:
            raise RuntimeError(f"{context} requires biased_oneMCch channel indices.")
        all_idx_t = channel_idx_t.to(device=self.device, dtype=torch.long).reshape(-1)
        idx_t = self._dr_to_torch(mi.Int32(idx), label="one_mc_channel_idx").long().reshape(-1)
        if int(all_idx_t.shape[0]) == int(idx_t.shape[0]):
            return all_idx_t.clamp(0, 2)
        if int(all_idx_t.shape[0]) <= 0:
            raise ValueError(f"{context} received empty biased_oneMCch channel index tensor.")
        if bool(torch.any(idx_t < 0)) or bool(torch.any(idx_t >= int(all_idx_t.shape[0]))):
            raise ValueError(
                f"{context} biased_oneMCch gather indices exceed channel tensor length {int(all_idx_t.shape[0])}."
            )
        return all_idx_t[idx_t].clamp(0, 2)

    def _apply_one_mc_channel_rgb_estimator(
        self,
        cell_rgb_t: torch.Tensor,
        channel_idx_t: torch.Tensor,
        channel_prob_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = int(cell_rgb_t.shape[0])
        channel_idx_t = self._normalize_one_mc_channel_idx(
            channel_idx_t,
            n,
            context="_apply_one_mc_channel_rgb_estimator",
        )
        if channel_prob_t is None:
            channel_prob_t = self._one_mc_channel_prob_for_indices(channel_idx_t, dtype=cell_rgb_t.dtype)
        else:
            channel_prob_t = channel_prob_t.to(device=self.device, dtype=cell_rgb_t.dtype).reshape(-1)
            if int(channel_prob_t.shape[0]) != n:
                raise ValueError(
                    "_apply_one_mc_channel_rgb_estimator probability length mismatch: "
                    f"got {int(channel_prob_t.shape[0])}, expected {n}."
                )
        selected = cell_rgb_t.gather(1, channel_idx_t.view(-1, 1)).squeeze(1)
        out = torch.zeros_like(cell_rgb_t)
        out.scatter_(1, channel_idx_t.view(-1, 1), (selected / channel_prob_t.clamp(min=1e-12)).view(-1, 1))
        return out

    def _one_mc_channel_probabilities(self, *, dtype: torch.dtype) -> torch.Tensor:
        if str(getattr(self, "importance_sampling_rgb_estimator", "biased_oneMCch")) == "biased_oneMCch_lum":
            probs = torch.tensor(
                self.ONE_MC_CHANNEL_LUMINANCE_WEIGHTS,
                device=self.device,
                dtype=dtype,
            )
        else:
            probs = torch.full((3,), 1.0 / 3.0, device=self.device, dtype=dtype)
        return probs / probs.sum().clamp(min=1e-12)

    def _one_mc_channel_prob_for_indices(self, channel_idx_t: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        dtype = dtype or torch.float32
        probs = self._one_mc_channel_probabilities(dtype=dtype)
        return probs[channel_idx_t.to(device=self.device, dtype=torch.long).clamp(0, 2)]

    def _sample_one_mc_channel_indices(self, n: int, *, dtype: torch.dtype) -> torch.Tensor:
        if int(n) <= 0:
            return torch.zeros((0,), device=self.device, dtype=torch.long)
        probs = self._one_mc_channel_probabilities(dtype=dtype)
        cdf = torch.cumsum(probs, dim=0)
        cdf[-1] = 1.0
        u = torch.rand((int(n),), device=self.device, dtype=dtype)
        return torch.searchsorted(cdf, u).to(torch.long).clamp(0, 2)

    def report_student_bbox_stats(self) -> None:
        if not self.collect_query_stats:
            return
        if not self.student_evaluator.is_enabled():
            return
        stats = self.student_evaluator.bbox_query_stats()
        total = int(stats["total"])
        finite = int(stats.get("finite", total))
        outside = int(stats["outside"])
        outside_finite = int(stats.get("outside_finite", outside))
        invalid_nonfinite = int(stats.get("invalid_nonfinite", max(0, outside - outside_finite)))
        freq_pct = 100.0 * float(stats["frequency"])
        outside_finite_freq_pct = 100.0 * float(
            stats.get("outside_finite_frequency", (outside_finite / finite) if finite > 0 else 0.0)
        )
        invalid_freq_pct = 100.0 * float(
            stats.get("invalid_nonfinite_frequency", (invalid_nonfinite / total) if total > 0 else 0.0)
        )
        msg = (
            "[Stats] Student bbox queries: "
            f"outside_all={outside}/{total} ({freq_pct:.6f}%), "
            f"outside_finite={outside_finite}/{finite} ({outside_finite_freq_pct:.6f}%), "
            f"invalid_nonfinite={invalid_nonfinite}/{total} ({invalid_freq_pct:.6f}%)"
        )
        source_stats = stats.get("source_stats", {})
        if isinstance(source_stats, dict) and source_stats:
            pieces = []
            for src_name, src_vals in source_stats.items():
                if not isinstance(src_vals, dict):
                    continue
                src_total = int(src_vals.get("total", 0))
                src_out = int(src_vals.get("outside_finite", 0))
                src_inv = int(src_vals.get("invalid_nonfinite", 0))
                pieces.append(f"{src_name}:outside_finite={src_out}/{src_total},invalid={src_inv}/{src_total}")
            if pieces:
                msg += ", sources={" + "; ".join(pieces) + "}"
        first_hit = stats.get("first_outside_hit", None)
        if first_hit is not None:
            msg += f", first_outside_finite_hit={first_hit}"
        first_invalid_hit = stats.get("first_invalid_hit", None)
        if first_invalid_hit is not None:
            msg += f", first_invalid_hit={first_invalid_hit}"
        print(msg)

    def report_importance_sampling_query_stats(self) -> None:
        if not self.collect_query_stats:
            return
        if not self._has_learned_importance_sampling():
            return
        if not hasattr(self.importance_sampler, "query_stats"):
            return
        stats = self.importance_sampler.query_stats()
        total = int(stats["total"])
        finite = int(stats.get("finite", total))
        outside = int(stats.get("outside", 0))
        outside_finite = int(stats.get("outside_finite", 0))
        invalid_nonfinite = int(stats.get("invalid_nonfinite", 0))
        invalid_aux = int(stats.get("invalid_aux", 0))
        freq_pct = 100.0 * float(stats.get("frequency", (outside / total) if total > 0 else 0.0))
        outside_finite_freq_pct = 100.0 * float(
            stats.get("outside_finite_frequency", (outside_finite / finite) if finite > 0 else 0.0)
        )
        invalid_freq_pct = 100.0 * float(
            stats.get("invalid_nonfinite_frequency", (invalid_nonfinite / total) if total > 0 else 0.0)
        )
        invalid_aux_freq_pct = 100.0 * float(
            stats.get("invalid_aux_frequency", (invalid_aux / total) if total > 0 else 0.0)
        )
        msg = (
            "[Stats] Importance-sampling queries: "
            f"outside_all={outside}/{total} ({freq_pct:.6f}%), "
            f"outside_finite={outside_finite}/{finite} ({outside_finite_freq_pct:.6f}%), "
            f"invalid_nonfinite={invalid_nonfinite}/{total} ({invalid_freq_pct:.6f}%), "
            f"invalid_aux={invalid_aux}/{total} ({invalid_aux_freq_pct:.6f}%)"
        )
        source_stats = stats.get("source_stats", {})
        if isinstance(source_stats, dict) and source_stats:
            pieces = []
            for src_name, src_vals in source_stats.items():
                if not isinstance(src_vals, dict):
                    continue
                src_total = int(src_vals.get("total", 0))
                src_out = int(src_vals.get("outside_finite", 0))
                src_inv = int(src_vals.get("invalid_nonfinite", 0))
                src_aux = int(src_vals.get("invalid_aux", 0))
                pieces.append(
                    f"{src_name}:outside_finite={src_out}/{src_total},invalid={src_inv}/{src_total},aux={src_aux}/{src_total}"
                )
            if pieces:
                msg += ", sources={" + "; ".join(pieces) + "}"
        first_hit = stats.get("first_outside_hit", None)
        if first_hit is not None:
            msg += f", first_outside_finite_hit={first_hit}"
        first_invalid_hit = stats.get("first_invalid_hit", None)
        if first_invalid_hit is not None:
            msg += f", first_invalid_hit={first_invalid_hit}"
        first_invalid_aux_hit = stats.get("first_invalid_aux_hit", None)
        if first_invalid_aux_hit is not None:
            msg += f", first_invalid_aux_hit={first_invalid_aux_hit}"
        print(msg)

    def report_timing_summary(self) -> None:
        if not self._timing_summary_enabled:
            return

        entries: list[str] = []
        if hasattr(self.student_evaluator, "timing_stats"):
            stats = self.student_evaluator.timing_stats()
            calls = int(stats.get("eval_calls", 0))
            secs = float(stats.get("eval_seconds", 0.0))
            avg_ms = (1000.0 * secs / calls) if calls > 0 else 0.0
            entries.append(
                "student_eval:calls={calls},total_s={secs:.3f},avg_ms={avg_ms:.3f}".format(
                    calls=calls,
                    secs=secs,
                    avg_ms=avg_ms,
                )
            )

        if self._has_learned_importance_sampling() and hasattr(self.importance_sampler, "timing_stats"):
            stats = self.importance_sampler.timing_stats()
            for key, label in (
                ("sample_dirs_and_pdf", "sample_dirs_and_pdf"),
                ("pdf_dirs", "pdf_dirs"),
            ):
                rec = stats.get(key, {})
                calls = int(rec.get("calls", 0))
                secs = float(rec.get("seconds", 0.0))
                avg_ms = (1000.0 * secs / calls) if calls > 0 else 0.0
                entries.append(
                    "{label}:calls={calls},total_s={secs:.3f},avg_ms={avg_ms:.3f}".format(
                        label=label,
                        calls=calls,
                        secs=secs,
                        avg_ms=avg_ms,
                    )
                )
            stage = stats.get("sample_dirs_and_pdf_stages", {})
            if stage:
                stage_parts = []
                for stage_name in ("mask_valid", "build_condition", "model_sampling", "map_and_pdf"):
                    if stage_name not in stage:
                        continue
                    secs = float(stage.get(stage_name, 0.0))
                    stage_parts.append(f"{stage_name}={secs:.3f}s")
                if stage_parts:
                    entries.append("sample_dirs_and_pdf_stages[" + ", ".join(stage_parts) + "]")

        stage_parts = []
        for stage_name, rec in self._timing_custom_stages.items():
            calls = int(rec[0])
            secs = float(rec[1])
            if calls <= 0 and secs <= 0.0:
                continue
            avg_ms = (1000.0 * secs / calls) if calls > 0 else 0.0
            stage_parts.append(f"{stage_name}={secs:.3f}s/{calls}({avg_ms:.2f}ms)")
        if stage_parts:
            entries.append("integrator_stages[" + ", ".join(stage_parts) + "]")

        if self._timing_bridges_enabled:
            stats = self._bridge_stats
            entries.append(
                "bridges:safe_compress={sc}({sc_lanes} lanes),torch={tb}({tb_lanes} lanes),"
                "is_model={im}({im_rows} rows),rgb_map_peak={rgb_mib:.1f}MiB,"
                "emitter_eval={ee},biased_cache=hit{hit}/miss{miss},fallback_peak={fb_mib:.1f}MiB".format(
                    sc=int(stats.get("safe_compress_calls", 0)),
                    sc_lanes=int(stats.get("safe_compress_lanes", 0)),
                    tb=int(stats.get("torch_bridge_calls", 0)),
                    tb_lanes=int(stats.get("torch_bridge_lanes", 0)),
                    im=int(stats.get("is_model_calls", 0)),
                    im_rows=int(stats.get("is_model_rows", 0)),
                    rgb_mib=float(stats.get("biased_rgb_map_bytes", 0)) / (1024.0 ** 2),
                    ee=int(stats.get("emitter_eval_calls", 0)),
                    hit=int(stats.get("biased_cache_hits", 0)),
                    miss=int(stats.get("biased_cache_misses", 0)),
                    fb_mib=float(stats.get("biased_cache_fallback_bytes", 0)) / (1024.0 ** 2),
                )
            )

        if entries:
            print("[Timing] " + "; ".join(entries))

    def _bridge_add(self, key: str, value: int = 1) -> None:
        if not self._timing_bridges_enabled:
            return
        self._bridge_stats[key] = int(self._bridge_stats.get(key, 0)) + int(value)

    def _bridge_max(self, key: str, value: int) -> None:
        if not self._timing_bridges_enabled:
            return
        self._bridge_stats[key] = max(int(self._bridge_stats.get(key, 0)), int(value))

    def _timing_begin(self) -> float:
        if not self._timing_summary_enabled:
            return 0.0
        return time.perf_counter()

    def _timing_end(self, key: str, start: float) -> None:
        if not self._timing_summary_enabled or start <= 0.0:
            return
        rec = self._timing_custom_stages.get(key)
        if rec is None:
            rec = [0, 0.0]
            self._timing_custom_stages[key] = rec
        rec[0] = int(rec[0]) + 1
        rec[1] = float(rec[1]) + (time.perf_counter() - float(start))

    def _dr_to_torch(self, value, *, label: str = "") -> torch.Tensor:
        _ = label
        if self._timing_bridges_enabled:
            self._bridge_add("torch_bridge_calls", 1)
            try:
                self._bridge_add("torch_bridge_lanes", int(dr.width(value)))
            except Exception:
                pass
        return value.torch().to(self.device)

    def _instance_idx_torch_from_emitter(self, emitter_dr) -> torch.Tensor | None:
        if self._n_custom <= 1:
            return None
        instance_idx_dr = self._resolve_instance_idx_from_emitter(emitter_dr)
        # Torch's DLPack bridge rejects Dr.Jit UInt32, so cast indices before crossing.
        return self._dr_to_torch(mi.Int32(instance_idx_dr), label="instance_idx_emitter").long()

    def _instance_idx_torch_from_shape(self, shape_dr) -> torch.Tensor | None:
        if self._n_custom <= 1:
            return None
        instance_idx_dr = self._resolve_instance_idx_from_shape(shape_dr)
        # Torch's DLPack bridge rejects Dr.Jit UInt32, so cast indices before crossing.
        return self._dr_to_torch(mi.Int32(instance_idx_dr), label="instance_idx_shape").long()

    def _timed_ray_intersect(self, scene: mi.Scene, ray: mi.Ray3f, active: mi.Bool) -> mi.SurfaceInteraction3f:
        t0 = self._timing_begin()
        result = scene.ray_intersect(ray, active)
        self._timing_end("ray_intersect", t0)
        return result

    def _timed_sample_emitter_manually(
        self,
        scene,
        si,
        sampler,
        test_visibility,
        active,
        ray,
        bsdf_ctx,
    ):
        t0 = self._timing_begin()
        result = self.sample_emitter_manually(
            scene,
            si,
            sampler,
            test_visibility,
            active,
            ray,
            bsdf_ctx,
        )
        self._timing_end("sample_emitter", t0)
        return result

    def _timed_bsdf_eval_pdf_sample(self, bsdf, bsdf_ctx, si, wo, sample1, sample2, active):
        t0 = self._timing_begin()
        result = bsdf.eval_pdf_sample(bsdf_ctx, si, wo, sample1, sample2, active)
        self._timing_end("bsdf_eval_pdf_sample", t0)
        return result

    def _timed_pdf_emitter_direction_manually(self, scene, ref, ds, active, ray_ref, bsdf_ctx, channel_idx):
        t0 = self._timing_begin()
        result = self.pdf_emitter_direction_manually(
            scene,
            ref,
            ds,
            active,
            ray_ref,
            bsdf_ctx,
            biased_one_mc_channel_idx_t=channel_idx,
        )
        self._timing_end("pdf_emitter_direction", t0)
        return result

    def _timed_eval_bsdf_hit_emitter_with_biased_override(
        self,
        emitter,
        si_ref,
        si_hit,
        ds,
        active,
        ray_ref,
        bsdf_ctx,
        channel_idx,
    ):
        t0 = self._timing_begin()
        result = self._eval_bsdf_hit_emitter_with_biased_override(
            emitter,
            si_ref,
            si_hit,
            ds,
            active,
            ray_ref,
            bsdf_ctx,
            biased_one_mc_channel_idx_t=channel_idx,
        )
        self._timing_end("bsdf_hit_emitter_eval", t0)
        return result

    def _timed_emitter_eval_with_components(
        self,
        emitter,
        si_hit,
        active,
        *,
        remap_geometry_cull_to_shell: bool = False,
    ):
        t0 = self._timing_begin()
        result = self._emitter_eval_with_components(
            emitter,
            si_hit,
            active,
            remap_geometry_cull_to_shell=remap_geometry_cull_to_shell,
        )
        self._timing_end("bsdf_hit_emitter_eval", t0)
        return result

    def _should_output_teacher_components(self) -> bool:
        return (
            bool(self.output_teacher_components)
            and self.teacher_evaluator.is_enabled()
            and (not self.student_evaluator.is_enabled())
        )

    def aov_names(self) -> list[str]:
        if self._should_output_teacher_components():
            return list(self.TEACHER_COMPONENT_AOV_NAMES)
        return []

    def _eval_learned_outputs(
        self,
        intersection_pos: torch.Tensor,
        world_dirs: torch.Tensor,
        normals: torch.Tensor,
        *,
        source: str = "unknown",
        si_like=None,
        return_components: bool = False,
        active_mask: torch.Tensor | None = None,
        assume_valid_inputs: bool = False,
        instance_idx_t: torch.Tensor | None = None,
        ray_origin_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        radius_compensation_override = (
            self._gather_radius_compensation_torch(
                instance_idx_t,
                n=int(intersection_pos.shape[0]),
                dtype=intersection_pos.dtype,
            )
            if instance_idx_t is not None
            else None
        )
        emitter_radius_override = (
            self._gather_radius_torch(
                instance_idx_t,
                n=int(intersection_pos.shape[0]),
                dtype=intersection_pos.dtype,
            )
            if instance_idx_t is not None
            else None
        )
        if self.student_evaluator.is_enabled():
            geo = self._gather_per_row_geo_torch(instance_idx_t) if instance_idx_t is not None else None
            if geo is not None:
                shell_center_override, bbox_min_override, bbox_span_override = geo
            else:
                shell_center_override = bbox_min_override = bbox_span_override = None
            radiance = self.student_evaluator.evaluate(
                intersection_pos,
                world_dirs,
                normals,
                coords_dir=self.coords_dir,
                dir_space=self.dir_space,
                dir_frame_mode=self.dir_frame_mode,
                mode="radiance",
                source=source,
                active_mask=active_mask,
                assume_valid_inputs=assume_valid_inputs,
                bbox_min_override=bbox_min_override,
                bbox_span_override=bbox_span_override,
                shell_center_override=shell_center_override,
                emitter_radius_override=emitter_radius_override,
                radius_compensation_override=radius_compensation_override,
            )
            return radiance, None
        if self.teacher_evaluator.is_enabled():
            if return_components:
                radiance, px, pw, pwk, invcos = self.teacher_evaluator.evaluate_components(
                    intersection_pos,
                    world_dirs,
                    normals,
                    si_like=si_like,
                    radius_compensation_override=radius_compensation_override,
                )
                if active_mask is not None:
                    mask = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1, 1)
                    zero = torch.zeros_like(radiance)
                    radiance = torch.where(mask, radiance, zero)
                    px = torch.where(mask, px, zero)
                    pw = torch.where(mask, pw, zero)
                    pwk = torch.where(mask, pwk, zero)
                    invcos = torch.where(mask, invcos, zero)
                return radiance, (px, pw, pwk, invcos)
            radiance = self.teacher_evaluator.evaluate_radiance(
                intersection_pos,
                world_dirs,
                normals,
                si_like=si_like,
                radius_compensation_override=radius_compensation_override,
            )
            if active_mask is not None:
                mask = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1, 1)
                radiance = torch.where(mask, radiance, torch.zeros_like(radiance))
            return radiance, None
        raise RuntimeError("Learned radiance requested but neither student nor teacher evaluator is enabled.")

    @staticmethod
    def _scatter_direction_sample_fields(dst: mi.DirectionSample3f, src: mi.DirectionSample3f, idx: mi.UInt32) -> None:
        dr.scatter(dst.p.x, src.p.x, idx)
        dr.scatter(dst.p.y, src.p.y, idx)
        dr.scatter(dst.p.z, src.p.z, idx)
        dr.scatter(dst.d.x, src.d.x, idx)
        dr.scatter(dst.d.y, src.d.y, idx)
        dr.scatter(dst.d.z, src.d.z, idx)
        dr.scatter(dst.n.x, src.n.x, idx)
        dr.scatter(dst.n.y, src.n.y, idx)
        dr.scatter(dst.n.z, src.n.z, idx)
        dr.scatter(dst.dist, src.dist, idx)

    @staticmethod
    def _sanitize_direction_sample_lanes(ds: mi.DirectionSample3f, mask: mi.Bool) -> None:
        """Zero unused lanes to avoid propagating undefined DirectionSample fields."""
        zero_p = mi.Point3f(0.0)
        zero_v = mi.Vector3f(0.0)
        ds.p = dr.select(mask, zero_p, ds.p)
        ds.d = dr.select(mask, zero_v, ds.d)
        ds.n = dr.select(mask, zero_v, ds.n)
        ds.dist = dr.select(mask, 0.0, ds.dist)
        ds.pdf = dr.select(mask, 0.0, ds.pdf)
        ds.delta = dr.select(mask, mi.Bool(False), ds.delta)

    def _appearance_query_dirs_from_forward(self, forward_dirs: torch.Tensor) -> torch.Tensor:
        forward_dirs = forward_dirs.to(device=self.device, dtype=torch.float32)
        if _is_ncl_appearance_arch(self.student_arch) and self.sphere_shell_mode:
            return -forward_dirs
        return forward_dirs

    def _remap_hit_to_shell_torch(
        self,
        ray_origin_t: torch.Tensor,
        forward_world_dirs_t: torch.Tensor,
        *,
        instance_idx_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ray_origin_t = ray_origin_t.to(device=self.device, dtype=torch.float32)
        forward_world_dirs_t = forward_world_dirs_t.to(device=self.device, dtype=torch.float32)
        n = int(ray_origin_t.shape[0])
        if n == 0:
            empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_mask = torch.zeros((0,), device=self.device, dtype=torch.bool)
            return empty_vec, empty_vec, empty_mask

        center_t = self._gather_center_torch(instance_idx_t, n=n, dtype=ray_origin_t.dtype)
        radius_t = self._gather_radius_torch(instance_idx_t, n=n, dtype=ray_origin_t.dtype)
        t_enter = compute_ray_sphere_intersection_torch(
            ray_origin_t,
            forward_world_dirs_t,
            center_t,
            radius_t,
            return_first_intersection=True,
        )
        valid_t = torch.isfinite(t_enter) & (t_enter > 0.0)
        shell_pos_t = ray_origin_t + forward_world_dirs_t * t_enter.unsqueeze(-1)
        shell_pos_t = torch.where(valid_t.unsqueeze(-1), shell_pos_t, torch.zeros_like(shell_pos_t))

        shell_nrm_t = shell_pos_t - center_t
        shell_nrm_len_t = torch.norm(shell_nrm_t, dim=-1, keepdim=True)
        valid_t = valid_t & torch.isfinite(shell_nrm_len_t.squeeze(-1)) & (shell_nrm_len_t.squeeze(-1) > 0.0)
        shell_nrm_t = torch.where(
            valid_t.unsqueeze(-1),
            shell_nrm_t / torch.clamp(shell_nrm_len_t, min=1e-12),
            torch.zeros_like(shell_nrm_t),
        )
        return shell_pos_t, shell_nrm_t, valid_t

    def _build_synthetic_direction_sample(
        self,
        ref_si: mi.SurfaceInteraction3f,
        dirs_world: mi.Vector3f,
    ) -> mi.DirectionSample3f:
        ds = dr.zeros(mi.DirectionSample3f, dr.width(dirs_world.x))
        surrogate_dist = max(2.0 * float(self.emitter_radius), 1e-4)
        ds.p = ref_si.p + dirs_world * surrogate_dist
        ds.d = dirs_world
        ds.n = mi.Normal3f(0.0)
        ds.dist = surrogate_dist
        return ds

    def _mask_points_on_emitter_support(self, points: mi.Point3f, active: mi.Bool) -> mi.Bool:
        finite = (
            dr.isfinite(points.x)
            & dr.isfinite(points.y)
            & dr.isfinite(points.z)
        )
        if self._n_custom <= 1:
            center_dr = mi.Point3f(self.center_vec[0], self.center_vec[1], self.center_vec[2])
            radius_tol = max(1e-6, 1e-4 * float(self.emitter_radius))
            support_radius = float(self.emitter_radius) * float(SPHERE_RADIUS_SHELL_MULTIPLIER) + radius_tol
            dist = dr.norm(points - center_dr)
            return active & finite & dr.isfinite(dist) & (dist <= support_radius)
        # Multi-instance: union of per-instance support spheres.
        in_any = mi.Bool(False)
        for k in range(self._n_custom):
            cx = float(self._instance_centers_t[k, 0].item())
            cy = float(self._instance_centers_t[k, 1].item())
            cz = float(self._instance_centers_t[k, 2].item())
            r_k = float(self._instance_emitter_radii_t[k].item())
            radius_tol = max(1e-6, 1e-4 * r_k)
            support_radius_k = r_k * float(SPHERE_RADIUS_SHELL_MULTIPLIER) + radius_tol
            center_dr = mi.Point3f(cx, cy, cz)
            dist = dr.norm(points - center_dr)
            in_any = in_any | (dr.isfinite(dist) & (dist <= support_radius_k))
        return active & finite & in_any

    def _mask_points_in_student_bbox(self, points: mi.Point3f, active: mi.Bool) -> mi.Bool:
        """Check that points are finite and within the student model's bbox (DrJit space).

        This catches stale/garbage positions from deep-bounce wavefront lanes
        that may carry arbitrary finite values far outside the learned support.
        For multi-instance, accept points within any instance's bbox.
        """
        eps = 1e-4
        finite = (
            dr.isfinite(points.x)
            & dr.isfinite(points.y)
            & dr.isfinite(points.z)
        )
        if self._n_custom > 1:
            in_any = mi.Bool(False)
            for k in range(self._n_custom):
                bmin_k = self._instance_bbox_mins_t[k].cpu().numpy()
                bspan_k = self._instance_bbox_spans_t[k].cpu().numpy()
                bmax_k = bmin_k + bspan_k
                in_k = (
                    (points.x >= float(bmin_k[0]) - eps) & (points.x <= float(bmax_k[0]) + eps)
                    & (points.y >= float(bmin_k[1]) - eps) & (points.y <= float(bmax_k[1]) + eps)
                    & (points.z >= float(bmin_k[2]) - eps) & (points.z <= float(bmax_k[2]) + eps)
                )
                in_any = in_any | in_k
            return active & finite & in_any
        bmin = self._drjit_bbox_min
        bmax = self._drjit_bbox_max
        in_bbox = (
            (points.x >= bmin[0] - eps) & (points.x <= bmax[0] + eps)
            & (points.y >= bmin[1] - eps) & (points.y <= bmax[1] + eps)
            & (points.z >= bmin[2] - eps) & (points.z <= bmax[2] + eps)
        )
        return active & finite & in_bbox

    def _ray_exit_distance_from_emitter_support(
        self,
        origin: mi.Point3f,
        direction: mi.Vector3f,
        active: mi.Bool,
    ) -> mi.Float:
        eps = 1e-6
        dir_norm = dr.maximum(dr.norm(direction), eps)
        dir_unit = direction / dir_norm

        center_dr = mi.Point3f(
            self._enclosing_center_vec[0],
            self._enclosing_center_vec[1],
            self._enclosing_center_vec[2],
        )
        radius_tol = max(1e-6, 1e-4 * self._enclosing_support_radius)
        support_radius = self._enclosing_support_radius + radius_tol

        rel = origin - center_dr
        b = dr.dot(rel, dir_unit)
        c = dr.dot(rel, rel) - (support_radius * support_radius)
        disc = dr.maximum(dr.square(b) - c, 0.0)
        sphere_exit = -b + dr.sqrt(disc)
        sphere_exit = dr.select(dr.isfinite(sphere_exit), sphere_exit, 0.0)
        sphere_exit = dr.maximum(sphere_exit, 0.0)

        bmin = self._enclosing_bbox_min
        bmax = self._enclosing_bbox_max
        dir_x = dr.select(dr.abs(dir_unit.x) > eps, dir_unit.x, dr.select(dir_unit.x >= 0.0, eps, -eps))
        dir_y = dr.select(dr.abs(dir_unit.y) > eps, dir_unit.y, dr.select(dir_unit.y >= 0.0, eps, -eps))
        dir_z = dr.select(dr.abs(dir_unit.z) > eps, dir_unit.z, dr.select(dir_unit.z >= 0.0, eps, -eps))

        tx1 = (bmin[0] - origin.x) / dir_x
        tx2 = (bmax[0] - origin.x) / dir_x
        ty1 = (bmin[1] - origin.y) / dir_y
        ty2 = (bmax[1] - origin.y) / dir_y
        tz1 = (bmin[2] - origin.z) / dir_z
        tz2 = (bmax[2] - origin.z) / dir_z

        tmin = dr.maximum(
            dr.minimum(tx1, tx2),
            dr.maximum(dr.minimum(ty1, ty2), dr.minimum(tz1, tz2)),
        )
        tmax = dr.minimum(
            dr.maximum(tx1, tx2),
            dr.minimum(dr.maximum(ty1, ty2), dr.maximum(tz1, tz2)),
        )
        bbox_hit = dr.isfinite(tmin) & dr.isfinite(tmax) & (tmax >= dr.maximum(tmin, 0.0))
        bbox_exit = dr.select(bbox_hit, dr.maximum(tmax, 0.0), 0.0)

        exit_t = dr.maximum(sphere_exit, bbox_exit)
        exit_t = dr.select(active, exit_t, 0.0)
        exit_t = dr.select(dr.isfinite(exit_t), exit_t, 0.0)
        return exit_t

    def _ray_exit_distance_from_instance_support(
        self,
        origin: mi.Point3f,
        direction: mi.Vector3f,
        instance_idx: mi.UInt32,
        active: mi.Bool,
    ) -> mi.Float:
        if self._n_custom <= 1:
            return self._ray_exit_distance_from_emitter_support(origin, direction, active)

        eps = 1e-6
        dir_norm = dr.maximum(dr.norm(direction), eps)
        dir_unit = direction / dir_norm

        center_dr, bbox_min_dr, bbox_span_dr, emitter_radius_dr = self._gather_per_row_geo_dr(instance_idx)
        bbox_max_dr = bbox_min_dr + bbox_span_dr
        radius_tol_dr = dr.maximum(1e-6, 1e-4 * emitter_radius_dr)
        support_radius_dr = emitter_radius_dr * float(SPHERE_RADIUS_SHELL_MULTIPLIER) + radius_tol_dr

        rel = origin - center_dr
        b = dr.dot(rel, dir_unit)
        c = dr.dot(rel, rel) - dr.square(support_radius_dr)
        disc = dr.maximum(dr.square(b) - c, 0.0)
        sphere_exit = -b + dr.sqrt(disc)
        sphere_exit = dr.select(dr.isfinite(sphere_exit), sphere_exit, 0.0)
        sphere_exit = dr.maximum(sphere_exit, 0.0)

        dir_x = dr.select(dr.abs(dir_unit.x) > eps, dir_unit.x, dr.select(dir_unit.x >= 0.0, eps, -eps))
        dir_y = dr.select(dr.abs(dir_unit.y) > eps, dir_unit.y, dr.select(dir_unit.y >= 0.0, eps, -eps))
        dir_z = dr.select(dr.abs(dir_unit.z) > eps, dir_unit.z, dr.select(dir_unit.z >= 0.0, eps, -eps))

        tx1 = (bbox_min_dr.x - origin.x) / dir_x
        tx2 = (bbox_max_dr.x - origin.x) / dir_x
        ty1 = (bbox_min_dr.y - origin.y) / dir_y
        ty2 = (bbox_max_dr.y - origin.y) / dir_y
        tz1 = (bbox_min_dr.z - origin.z) / dir_z
        tz2 = (bbox_max_dr.z - origin.z) / dir_z

        tmin = dr.maximum(
            dr.minimum(tx1, tx2),
            dr.maximum(dr.minimum(ty1, ty2), dr.minimum(tz1, tz2)),
        )
        tmax = dr.minimum(
            dr.maximum(tx1, tx2),
            dr.minimum(dr.maximum(ty1, ty2), dr.maximum(tz1, tz2)),
        )
        bbox_hit = dr.isfinite(tmin) & dr.isfinite(tmax) & (tmax >= dr.maximum(tmin, 0.0))
        bbox_exit = dr.select(bbox_hit, dr.maximum(tmax, 0.0), 0.0)

        exit_t = dr.maximum(sphere_exit, bbox_exit)
        exit_t = dr.select(active, exit_t, 0.0)
        exit_t = dr.select(dr.isfinite(exit_t), exit_t, 0.0)
        return exit_t

    def _ray_entry_distance_to_emitter_support(
        self,
        origin: mi.Point3f,
        direction: mi.Vector3f,
        active: mi.Bool,
    ) -> mi.Float:
        eps = 1e-6
        dir_norm = dr.maximum(dr.norm(direction), eps)
        dir_unit = direction / dir_norm

        center_dr = mi.Point3f(
            self._enclosing_center_vec[0],
            self._enclosing_center_vec[1],
            self._enclosing_center_vec[2],
        )
        radius_tol = max(1e-6, 1e-4 * self._enclosing_support_radius)
        support_radius = self._enclosing_support_radius + radius_tol

        rel = origin - center_dr
        b = dr.dot(rel, dir_unit)
        c = dr.dot(rel, rel) - (support_radius * support_radius)
        disc = dr.square(b) - c
        has_intersection = active & dr.isfinite(disc) & (disc >= 0.0)
        sqrt_disc = dr.sqrt(dr.maximum(disc, 0.0))

        t_near = -b - sqrt_disc
        t_far = -b + sqrt_disc
        entry_t = dr.select(t_near >= 0.0, t_near, dr.select(t_far >= 0.0, t_far, 0.0))
        entry_t = dr.select(has_intersection, entry_t, 0.0)
        entry_t = dr.select(dr.isfinite(entry_t), entry_t, 0.0)
        return entry_t

    def _ray_entry_distance_to_instance_support(
        self,
        origin: mi.Point3f,
        direction: mi.Vector3f,
        instance_idx: mi.UInt32,
        active: mi.Bool,
    ) -> mi.Float:
        if self._n_custom <= 1:
            return self._ray_entry_distance_to_emitter_support(origin, direction, active)

        eps = 1e-6
        dir_norm = dr.maximum(dr.norm(direction), eps)
        dir_unit = direction / dir_norm

        center_dr, _bbox_min_dr, _bbox_span_dr, emitter_radius_dr = self._gather_per_row_geo_dr(instance_idx)
        radius_tol_dr = dr.maximum(1e-6, 1e-4 * emitter_radius_dr)
        support_radius_dr = emitter_radius_dr * float(SPHERE_RADIUS_SHELL_MULTIPLIER) + radius_tol_dr

        rel = origin - center_dr
        b = dr.dot(rel, dir_unit)
        c = dr.dot(rel, rel) - dr.square(support_radius_dr)
        disc = dr.square(b) - c
        has_intersection = active & dr.isfinite(disc) & (disc >= 0.0)
        sqrt_disc = dr.sqrt(dr.maximum(disc, 0.0))

        t_near = -b - sqrt_disc
        t_far = -b + sqrt_disc
        entry_t = dr.select(t_near >= 0.0, t_near, dr.select(t_far >= 0.0, t_far, 0.0))
        entry_t = dr.select(has_intersection, entry_t, 0.0)
        entry_t = dr.select(dr.isfinite(entry_t), entry_t, 0.0)
        return entry_t

    def _maybe_skip_past_emitter_support(
        self,
        scene: mi.Scene,
        si: mi.SurfaceInteraction3f,
        bsdf_sample: mi.BSDFSample3f,
        direction_world: mi.Vector3f,
        active: mi.Bool,
    ) -> mi.Ray3f:
        ray_default = si.spawn_ray(direction_world)
        active = active & si.is_valid()

        if any(p is not None for p in self._custom_shape_ptrs_list):
            is_custom = active & self._is_custom_shape_dr(si.shape)
        else:
            emitter = si.emitter(scene, active)
            is_custom = active & self._mask_has_emitter_ptr(emitter, active) & self._is_custom_emitter_dr(emitter)

        is_delta_transmission = active & mi.has_flag(bsdf_sample.sampled_type, mi.BSDFFlags.DeltaTransmission)
        skip_mask = is_custom & is_delta_transmission

        if self._n_custom > 1:
            instance_idx_dr = self._resolve_instance_idx_from_shape(si.shape)
            exit_t = self._ray_exit_distance_from_instance_support(si.p, direction_world, instance_idx_dr, skip_mask)
        else:
            exit_t = self._ray_exit_distance_from_emitter_support(si.p, direction_world, skip_mask)
        skip_eps = max(1e-5, 1e-4 * float(self.emitter_radius))
        skip_t = dr.maximum(exit_t + skip_eps, skip_eps)
        new_origin = si.p + direction_world * skip_t
        ray_skip = mi.Ray3f(new_origin, direction_world, ray_default.time, ray_default.wavelengths)
        return dr.select(skip_mask, ray_skip, ray_default)

    def _is_custom_transparency_hit(
        self,
        scene: mi.Scene,
        si: mi.SurfaceInteraction3f,
        ray_in: mi.Ray3f,
        active: mi.Bool,
    ) -> mi.Bool:
        active = active & si.is_valid()
        if any(p is not None for p in self._custom_shape_ptrs_list):
            is_custom = active & self._is_custom_shape_dr(si.shape)
        else:
            emitter = si.emitter(scene, active)
            is_custom = active & self._mask_has_emitter_ptr(emitter, active) & self._is_custom_emitter_dr(emitter)
        if not bool(dr.any(is_custom)):
            return mi.Bool(False)
        bsdf = si.bsdf(ray_in)
        has_delta_transmission = active & mi.has_flag(bsdf.flags(), mi.BSDFFlags.DeltaTransmission)
        return is_custom & has_delta_transmission

    def _safe_compress(self, mask: mi.Bool) -> tuple[mi.UInt32, int]:
        """Compress a mask to indices, returning the indices and actual count.

        Inside DrJit's symbolic ``while`` loop, ``dr.compress`` may return a
        fixed-width array padded to the maximum width across all loop
        iterations.  The extra entries contain garbage indices that would
        corrupt subsequent ``dr.gather`` / ``dr.scatter`` calls.  This helper
        evaluates both the compressed indices *and* the true count, then
        truncates the index array to exactly the valid entries.
        """
        idx = dr.compress(mask)
        n_dr = dr.count(mask)
        dr.eval(idx, n_dr)
        n = int(n_dr[0])
        self._bridge_add("safe_compress_calls", 1)
        self._bridge_add("safe_compress_lanes", n)
        if n == 0:
            return mi.UInt32(), 0
        w = dr.width(idx)
        if w > n:
            idx = dr.gather(mi.UInt32, idx, dr.arange(mi.UInt32, n))
            dr.eval(idx)
        return idx, n

    @staticmethod
    def _mask_has_emitter_ptr(emitter_ptr: mi.EmitterPtr, active: mi.Bool) -> mi.Bool:
        # Non-emissive hits return null emitter pointers; keep only lanes with an actual emitter.
        null_ptr = dr.zeros(mi.EmitterPtr, dr.width(emitter_ptr))
        return active & (emitter_ptr != null_ptr)

    def _prepare_uniform_center_torch(self, center, *, n: int, dtype: torch.dtype) -> torch.Tensor:
        center_t = center.to(device=self.device, dtype=dtype)
        if center_t.ndim == 1:
            center_t = center_t.unsqueeze(0)
        if int(center_t.shape[0]) == 1:
            center_t = center_t.expand(n, -1)
        elif int(center_t.shape[0]) != int(n):
            raise ValueError(
                "Center batch mismatch in uniform directional sampling: "
                f"got {int(center_t.shape[0])}, expected {int(n)}."
            )
        return center_t

    def _prepare_uniform_scalar_torch(self, value, *, n: int, dtype: torch.dtype, name: str) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            out = value.to(device=self.device, dtype=dtype)
            if out.ndim == 0:
                out = out.unsqueeze(0)
            out = out.reshape(-1)
            if int(out.shape[0]) == 1:
                out = out.expand(n)
            elif int(out.shape[0]) != int(n):
                raise ValueError(
                    f"{name} batch mismatch in uniform directional sampling: "
                    f"got {int(out.shape[0])}, expected {int(n)}."
                )
            return out
        return torch.full((n,), float(value), device=self.device, dtype=dtype)

    def _uniform_directional_theta_max(
        self,
        point_t: torch.Tensor,
        center_t: torch.Tensor,
        *,
        mode: str,
        radius_t: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if mode == "uniform_hem":
            return torch.full(
                (int(point_t.shape[0]),),
                0.5 * float(torch.pi),
                device=self.device,
                dtype=point_t.dtype,
            )
        if mode == "uniform_sphcap":
            radius_t = self._prepare_uniform_scalar_torch(
                radius_t if radius_t is not None else float(self.emitter_radius),
                n=int(point_t.shape[0]),
                dtype=point_t.dtype,
                name="radius",
            )
            return theta_c_from_point(point_t, center_t, radius_t)
        raise ValueError(f"Unsupported uniform directional mode '{mode}'.")

    def _sample_uniform_directional_dirs_and_pdf(
        self,
        point: torch.Tensor,
        *,
        mode: str,
        active_mask: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(point.shape[0])
        if n == 0:
            empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
            return empty_vec, empty_pdf

        point_t = point.to(device=self.device, dtype=torch.float32)
        center_t = self._prepare_uniform_center_torch(
            center_t_override if center_t_override is not None else self.center,
            n=n,
            dtype=point_t.dtype,
        )
        radius_t = self._prepare_uniform_scalar_torch(
            radius_t_override if radius_t_override is not None else float(self.emitter_radius),
            n=n,
            dtype=point_t.dtype,
            name="radius",
        )
        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
            if int(active_mask_t.shape[0]) != n:
                raise ValueError(
                    "active_mask length mismatch in _sample_uniform_directional_dirs_and_pdf: "
                    f"got {active_mask_t.shape[0]}, expected {n}."
                )

        dirs_world_full = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
        axis = center_t - point_t
        axis_norm = torch.norm(axis, dim=-1)
        finite_mask = torch.isfinite(point_t).all(dim=-1) & torch.isfinite(axis).all(dim=-1) & torch.isfinite(axis_norm)
        valid_mask = active_mask_t & finite_mask & (axis_norm > 1e-12)
        if not bool(torch.any(valid_mask)):
            return dirs_world_full, q_dir_full

        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        point_v = point_t[valid_idx]
        center_v = center_t[valid_idx]
        axis_v = center_v - point_v
        theta_max = self._uniform_directional_theta_max(point_v, center_v, mode=mode, radius_t=radius_t[valid_idx])
        uv01 = torch.rand((int(valid_idx.shape[0]), 2), device=self.device, dtype=point_v.dtype)
        # Uniform-cap fallback: must use an area-preserving UV->cap map so that
        # uniform [0,1]^2 samples map to uniform-on-cap directions, matching the
        # constant PDF q_dir = 1 / Omega(theta_max) reported below. The NF
        # cap_parameterization is irrelevant here -- "theta" is NOT area
        # preserving and would silently bias this fallback path.
        dirs_world = cap_uv_to_dir(
            uv01,
            axis_v,
            theta_max,
            parameterization="equal_area_square",
        )
        solid_angle = (2.0 * torch.pi * (1.0 - torch.cos(theta_max))).clamp(min=1e-12)
        q_dir = torch.reciprocal(solid_angle)

        dirs_world_full[valid_idx] = dirs_world
        q_dir_full[valid_idx] = q_dir
        return dirs_world_full, q_dir_full

    def _pdf_uniform_directional_dirs(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        mode: str,
        active_mask: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        n = int(point.shape[0])
        if n == 0:
            return torch.zeros((0,), device=self.device, dtype=torch.float32)

        point_t = point.to(device=self.device, dtype=torch.float32)
        dirs_t = dirs_world.to(device=self.device, dtype=torch.float32)
        center_t = self._prepare_uniform_center_torch(
            center_t_override if center_t_override is not None else self.center,
            n=n,
            dtype=point_t.dtype,
        )
        radius_t = self._prepare_uniform_scalar_torch(
            radius_t_override if radius_t_override is not None else float(self.emitter_radius),
            n=n,
            dtype=point_t.dtype,
            name="radius",
        )
        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
            if int(active_mask_t.shape[0]) != n:
                raise ValueError(
                    "active_mask length mismatch in _pdf_uniform_directional_dirs: "
                    f"got {active_mask_t.shape[0]}, expected {n}."
                )

        q_dir_full = torch.zeros((n,), device=self.device, dtype=torch.float32)
        axis = center_t - point_t
        axis_norm = torch.norm(axis, dim=-1)
        dir_norm = torch.norm(dirs_t, dim=-1)
        finite_mask = (
            torch.isfinite(point_t).all(dim=-1)
            & torch.isfinite(dirs_t).all(dim=-1)
            & torch.isfinite(axis).all(dim=-1)
            & torch.isfinite(axis_norm)
            & torch.isfinite(dir_norm)
        )
        valid_mask = active_mask_t & finite_mask & (axis_norm > 1e-12) & (dir_norm > 1e-12)
        if not bool(torch.any(valid_mask)):
            return q_dir_full

        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        point_v = point_t[valid_idx]
        center_v = center_t[valid_idx]
        dirs_v = torch.nn.functional.normalize(dirs_t[valid_idx], dim=-1)
        axis_v = torch.nn.functional.normalize(center_v - point_v, dim=-1)
        theta_max = self._uniform_directional_theta_max(point_v, center_v, mode=mode, radius_t=radius_t[valid_idx])
        cos_theta_min = torch.cos(theta_max)
        cos_theta = torch.sum(dirs_v * axis_v, dim=-1)
        inside = cos_theta >= (cos_theta_min - 1e-6)
        solid_angle = (2.0 * torch.pi * (1.0 - cos_theta_min)).clamp(min=1e-12)
        q_dir_full[valid_idx] = torch.where(inside, torch.reciprocal(solid_angle), torch.zeros_like(solid_angle))
        return q_dir_full

    def _sample_custom_directional_dirs_and_pdf(
        self,
        point: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        center_t = center_t_override if center_t_override is not None else self.center
        radius_t = radius_t_override if radius_t_override is not None else float(self.emitter_radius)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else float(self.max_distance)
        if self.importance_sampling_mode == "learned":
            return self.importance_sampler.sample_dirs_and_pdf(
                point,
                center=center_t,
                radius=radius_t,
                max_distance=max_distance_t,
                active_mask=active_mask,
            )
        if self.importance_sampling_mode in {"uniform_hem", "uniform_sphcap"}:
            return self._sample_uniform_directional_dirs_and_pdf(
                point,
                mode=self.importance_sampling_mode,
                active_mask=active_mask,
                center_t_override=center_t,
                radius_t_override=radius_t,
            )
        raise RuntimeError(
            "Directional custom-emitter proposal requested, but importance_sampling_mode "
            f"is '{self.importance_sampling_mode}'."
        )

    def _pdf_custom_directional_dirs(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        center_t = center_t_override if center_t_override is not None else self.center
        radius_t = radius_t_override if radius_t_override is not None else float(self.emitter_radius)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else float(self.max_distance)
        if self.importance_sampling_mode == "learned":
            return self.importance_sampler.pdf_dirs(
                point,
                dirs_world,
                center=center_t,
                radius=radius_t,
                max_distance=max_distance_t,
                active_mask=active_mask,
            )
        if self.importance_sampling_mode in {"uniform_hem", "uniform_sphcap"}:
            return self._pdf_uniform_directional_dirs(
                point,
                dirs_world,
                mode=self.importance_sampling_mode,
                active_mask=active_mask,
                center_t_override=center_t,
                radius_t_override=radius_t,
            )
        raise RuntimeError(
            "Directional custom-emitter pdf requested, but importance_sampling_mode "
            f"is '{self.importance_sampling_mode}'."
        )

    def _pdf_and_cellrgb_biased_for_dir(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._uses_biased_rgb_discrete_estimator():
            raise RuntimeError("Biased RGB PDF requested while biased RGB discrete IS is not enabled.")
        center_t = center_t_override if center_t_override is not None else self.center
        radius_t = radius_t_override if radius_t_override is not None else float(self.emitter_radius)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else float(self.max_distance)
        q_t, cell_rgb_t = self.importance_sampler.pdf_and_cellrgb_biased_for_dir(
            point,
            dirs_world,
            center=center_t,
            radius=radius_t,
            max_distance=max_distance_t,
            active_mask=active_mask,
            interpolation=self.biased_grid_lookup_mode,
        )
        # The RGB discrete IS checkpoint predicts raw UV-space radiance.
        # Match the student/teacher evaluator path by applying the runtime
        # radiance scaling before the integrator uses it as emitted radiance.
        cell_rgb_t = self._apply_biased_rgb_runtime_scale(
            cell_rgb_t,
            radius_compensation_t_override=radius_compensation_t_override,
        )
        cell_rgb_t = self._apply_biased_luminance_rgb_estimator(cell_rgb_t)
        return q_t, cell_rgb_t

    def _predict_biased_rgb_map_for_points(
        self,
        point_t: torch.Tensor,
        center_t: torch.Tensor,
        *,
        radius_t: torch.Tensor | None = None,
        max_distance_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(point_t.shape[0])
        radius_t = radius_t if radius_t is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t if max_distance_t is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        theta_c = theta_c_from_point(point_t, center_t, radius_t)
        condition = self.importance_sampler._build_condition(
            point_t,
            center_t,
            theta_c,
            max_distance=max_distance_t,
            enforce_max_distance=False,
        )
        if condition.shape[1] != self.importance_sampler.condition_dim:
            raise ValueError(
                "Importance-sampling condition dimension mismatch: "
                f"model expects {self.importance_sampler.condition_dim}, built {condition.shape[1]}."
            )
        self._bridge_add("is_model_calls", 1)
        self._bridge_add("is_model_rows", int(condition.shape[0]))
        rgb_map = self.importance_sampler._predict_discrete_rgb_linear_map_tiled(condition)
        if self._timing_bridges_enabled:
            self._bridge_max("biased_rgb_map_bytes", int(rgb_map.numel()) * int(rgb_map.element_size()))
        return rgb_map, theta_c

    def _precompute_biased_rgb_for_points(self, point_t: torch.Tensor) -> dict:
        point_t = point_t.to(device=self.device, dtype=torch.float32)
        n = int(point_t.shape[0])
        center_t = self.importance_sampler._prepare_center(self.center, n=n, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t)
        mass_grid = self.importance_sampler._discrete_rgb_biased_cell_mass_grid(rgb_map, theta_c)
        return {
            "point_t": point_t,
            "center_t": center_t,
            "rgb_map": rgb_map,
            "theta_c": theta_c,
            "mass_grid": mass_grid,
        }

    def _biased_rgb_cache_estimated_peak_bytes(self, n: int) -> int:
        h = int(getattr(self.importance_sampler, "discrete_grid_resolution", 16) or 16)
        w = h
        # Cache holds rgb_map (3 channels) and mass_grid (1 channel), while PDF
        # lookup sanitizes/indexes a few temporaries. Keep estimate conservative.
        bytes_per_float = 4
        peak_tensor_factor = 8
        return int(n) * h * w * bytes_per_float * peak_tensor_factor

    def _bsdf_weighted_biased_mass_grid(
        self,
        si_ref: mi.SurfaceInteraction3f,
        ray_ref: mi.Ray3f,
        bsdf_ctx: mi.BSDFContext,
        point_t: torch.Tensor,
        center_t: torch.Tensor,
        radius_t: torch.Tensor,
        rgb_map: torch.Tensor,
        theta_c: torch.Tensor,
        active_mask_t: torch.Tensor,
    ) -> torch.Tensor:
        rgb_map = torch.nan_to_num(
            rgb_map.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        if rgb_map.ndim != 4 or int(rgb_map.shape[1]) != 3:
            raise RuntimeError(f"Expected RGB discrete map with shape (N,3,H,W), got {tuple(rgb_map.shape)}.")
        n = int(rgb_map.shape[0])
        h = int(rgb_map.shape[2])
        w = int(rgb_map.shape[3])
        if n == 0:
            return torch.zeros((0, h, w), device=self.device, dtype=torch.float32)

        active_mask_t = active_mask_t.to(device=self.device, dtype=torch.bool).reshape(-1)
        if int(active_mask_t.shape[0]) != n:
            raise ValueError(
                "active_mask length mismatch in _bsdf_weighted_biased_mass_grid: "
                f"got {active_mask_t.shape[0]}, expected {n}."
            )

        cell_count = h * w
        total = n * cell_count
        uv_centers = self.importance_sampler._cell_center_uv01_grid(h, w, dtype=rgb_map.dtype)
        mean_jac = self.importance_sampler._sphcap_cell_mean_jacobian_grid(
            theta_c,
            h=h,
            w=w,
            dtype=rgb_map.dtype,
        )
        rgb_flat = rgb_map.permute(0, 2, 3, 1).reshape(total, 3)
        mean_jac_flat = mean_jac.reshape(total)
        mass_flat = torch.zeros((total,), device=self.device, dtype=torch.float32)

        idx_rep_all = dr.repeat(dr.arange(mi.UInt32, n), cell_count)
        tile = int(self.is_max_batch) if int(self.is_max_batch) > 0 else int(self.max_batch)
        tile = max(tile, 1)
        for start in range(0, total, tile):
            end = min(total, start + tile)
            flat_idx_t = torch.arange(start, end, device=self.device, dtype=torch.long)
            row_t = torch.div(flat_idx_t, cell_count, rounding_mode="floor")
            cell_t = flat_idx_t - (row_t * cell_count)
            active_t = active_mask_t[row_t]
            if not bool(torch.any(active_t)):
                continue

            uv_t = uv_centers[cell_t]
            axis_t = center_t[row_t] - point_t[row_t]
            theta_t = theta_c[row_t]
            radius_rows_t = radius_t[row_t]
            dirs_t, _jac_t = self.importance_sampler._uv_to_dir_and_jacobian(
                uv_t,
                axis_t,
                theta_t,
                radius=radius_rows_t,
            )
            flat_idx_dr = dr.arange(mi.UInt32, end - start) + start
            idx_ref = dr.gather(mi.UInt32, idx_rep_all, flat_idx_dr)
            si_rep = dr.gather(mi.SurfaceInteraction3f, si_ref, idx_ref)
            ray_rep = dr.gather(mi.Ray3f, ray_ref, idx_ref)
            dirs_mi = mi.Vector3f(Array3f(dirs_t.swapaxes(0, 1)))
            wo_local = si_rep.to_local(dirs_mi)
            bsdf = si_rep.bsdf(ray_rep)
            bsdf_val = bsdf.eval(bsdf_ctx, si_rep, wo_local, dr.full(mi.Bool, True, end - start))
            bsdf_t = self._dr_to_torch(bsdf_val, label="bsdf_mass_grid").swapaxes(0, 1).float()
            bsdf_t = torch.nan_to_num(bsdf_t, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            weighted_rgb = rgb_flat[flat_idx_t] * bsdf_t
            lum_t = self.importance_sampler._map_luminance(weighted_rgb)
            mass_flat[flat_idx_t] = torch.where(active_t, lum_t * mean_jac_flat[flat_idx_t], torch.zeros_like(lum_t))

        mass_grid = mass_flat.reshape(n, h, w)
        mass_grid = torch.where(active_mask_t.view(n, 1, 1), mass_grid, torch.zeros_like(mass_grid))
        return torch.nan_to_num(mass_grid, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

    def _cos_weighted_biased_mass_grid(
        self,
        si_ref: mi.SurfaceInteraction3f,
        point_t: torch.Tensor,
        center_t: torch.Tensor,
        radius_t: torch.Tensor,
        rgb_map: torch.Tensor,
        theta_c: torch.Tensor,
        active_mask_t: torch.Tensor,
    ) -> torch.Tensor:
        rgb_map = torch.nan_to_num(
            rgb_map.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        if rgb_map.ndim != 4 or int(rgb_map.shape[1]) != 3:
            raise RuntimeError(f"Expected RGB discrete map with shape (N,3,H,W), got {tuple(rgb_map.shape)}.")
        n = int(rgb_map.shape[0])
        h = int(rgb_map.shape[2])
        w = int(rgb_map.shape[3])
        if n == 0:
            return torch.zeros((0, h, w), device=self.device, dtype=torch.float32)

        active_mask_t = active_mask_t.to(device=self.device, dtype=torch.bool).reshape(-1)
        if int(active_mask_t.shape[0]) != n:
            raise ValueError(
                "active_mask length mismatch in _cos_weighted_biased_mass_grid: "
                f"got {active_mask_t.shape[0]}, expected {n}."
            )

        cell_count = h * w
        total = n * cell_count
        uv_centers = self.importance_sampler._cell_center_uv01_grid(h, w, dtype=rgb_map.dtype)
        mean_jac = self.importance_sampler._sphcap_cell_mean_jacobian_grid(
            theta_c,
            h=h,
            w=w,
            dtype=rgb_map.dtype,
        )
        lum_flat = self.importance_sampler._map_luminance(
            rgb_map.permute(0, 2, 3, 1).reshape(total, 3)
        ).reshape(total)
        mean_jac_flat = mean_jac.reshape(total)
        mass_flat = torch.zeros((total,), device=self.device, dtype=torch.float32)

        idx_rep_all = dr.repeat(dr.arange(mi.UInt32, n), cell_count)
        tile = int(self.is_max_batch) if int(self.is_max_batch) > 0 else int(self.max_batch)
        tile = max(tile, 1)
        for start in range(0, total, tile):
            end = min(total, start + tile)
            flat_idx_t = torch.arange(start, end, device=self.device, dtype=torch.long)
            row_t = torch.div(flat_idx_t, cell_count, rounding_mode="floor")
            cell_t = flat_idx_t - (row_t * cell_count)
            active_t = active_mask_t[row_t]
            if not bool(torch.any(active_t)):
                continue

            uv_t = uv_centers[cell_t]
            axis_t = center_t[row_t] - point_t[row_t]
            theta_t = theta_c[row_t]
            radius_rows_t = radius_t[row_t]
            dirs_t, _jac_t = self.importance_sampler._uv_to_dir_and_jacobian(
                uv_t,
                axis_t,
                theta_t,
                radius=radius_rows_t,
            )
            flat_idx_dr = dr.arange(mi.UInt32, end - start) + start
            idx_ref = dr.gather(mi.UInt32, idx_rep_all, flat_idx_dr)
            si_rep = dr.gather(mi.SurfaceInteraction3f, si_ref, idx_ref)
            dirs_mi = mi.Vector3f(Array3f(dirs_t.swapaxes(0, 1)))
            wo_local = si_rep.to_local(dirs_mi)
            cos_dr = dr.select(si_rep.wi.z >= 0.0, wo_local.z, -wo_local.z)
            cos_t = self._dr_to_torch(cos_dr, label="cos_mass_grid").float()
            cos_t = torch.nan_to_num(cos_t, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            mass_t = lum_flat[flat_idx_t] * cos_t * mean_jac_flat[flat_idx_t]
            mass_flat[flat_idx_t] = torch.where(active_t, mass_t, torch.zeros_like(mass_t))

        mass_grid = mass_flat.reshape(n, h, w)
        mass_grid = torch.where(active_mask_t.view(n, 1, 1), mass_grid, torch.zeros_like(mass_grid))
        return torch.nan_to_num(mass_grid, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

    def _one_mc_channel_biased_mass_grid(
        self,
        rgb_map: torch.Tensor,
        theta_c: torch.Tensor,
        channel_idx_t: torch.Tensor,
        active_mask_t: torch.Tensor,
    ) -> torch.Tensor:
        rgb_map = torch.nan_to_num(
            rgb_map.to(device=self.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)
        if rgb_map.ndim != 4 or int(rgb_map.shape[1]) != 3:
            raise RuntimeError(f"Expected RGB discrete map with shape (N,3,H,W), got {tuple(rgb_map.shape)}.")
        n = int(rgb_map.shape[0])
        h = int(rgb_map.shape[2])
        w = int(rgb_map.shape[3])
        if n == 0:
            return torch.zeros((0, h, w), device=self.device, dtype=torch.float32)

        channel_idx_t = self._normalize_one_mc_channel_idx(
            channel_idx_t,
            n,
            context="_one_mc_channel_biased_mass_grid",
        )
        active_mask_t = active_mask_t.to(device=self.device, dtype=torch.bool).reshape(-1)
        if int(active_mask_t.shape[0]) != n:
            raise ValueError(
                "active_mask length mismatch in _one_mc_channel_biased_mass_grid: "
                f"got {active_mask_t.shape[0]}, expected {n}."
            )

        rgb_nhwc = rgb_map.permute(0, 2, 3, 1)
        channel_grid = rgb_nhwc.gather(
            3,
            channel_idx_t.view(n, 1, 1, 1).expand(n, h, w, 1),
        ).squeeze(3)
        mean_jac = self.importance_sampler._sphcap_cell_mean_jacobian_grid(
            theta_c,
            h=h,
            w=w,
            dtype=rgb_map.dtype,
        )
        mass_grid = channel_grid * mean_jac
        mass_grid = torch.where(active_mask_t.view(n, 1, 1), mass_grid, torch.zeros_like(mass_grid))
        return torch.nan_to_num(mass_grid, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

    def _sample_rgb_biased_one_mc_channel_dirs_pdf_radiance_for_points(
        self,
        point_t: torch.Tensor,
        *,
        active_mask_t: torch.Tensor,
        channel_idx_t: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        point_t = point_t.to(device=self.device, dtype=torch.float32)
        n = int(point_t.shape[0])
        if n == 0:
            empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
            empty_rgb = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_ch = torch.zeros((0,), device=self.device, dtype=torch.long)
            return empty_vec, empty_pdf, empty_rgb, empty_ch

        active_mask_t = active_mask_t.to(device=self.device, dtype=torch.bool).reshape(-1)
        if int(active_mask_t.shape[0]) != n:
            raise ValueError(
                "active_mask length mismatch in _sample_rgb_biased_one_mc_channel_dirs_pdf_radiance_for_points: "
                f"got {active_mask_t.shape[0]}, expected {n}."
        )
        if channel_idx_t is None:
            channel_idx_t = self._sample_one_mc_channel_indices(n, dtype=point_t.dtype)
        channel_idx_t = self._normalize_one_mc_channel_idx(
            channel_idx_t,
            n,
            context="_sample_rgb_biased_one_mc_channel_dirs_pdf_radiance_for_points",
        )
        channel_prob_t = self._one_mc_channel_prob_for_indices(channel_idx_t, dtype=point_t.dtype)

        center_input = center_t_override if center_t_override is not None else self.center
        center_t = self.importance_sampler._prepare_center(center_input, n=n, dtype=point_t.dtype)
        radius_t = radius_t_override if radius_t_override is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t, radius_t=radius_t, max_distance_t=max_distance_t)
        mass_grid = self._one_mc_channel_biased_mass_grid(
            rgb_map,
            theta_c,
            channel_idx_t,
            active_mask_t,
        )
        dirs_t, q_t, cell_rgb_t = self.importance_sampler.sample_rgb_biased_dirs_pdf_radiance_from_mass_grid(
            point_t,
            center=center_t,
            radius=radius_t,
            mass_grid=mass_grid,
            rgb_map=rgb_map,
            active_mask=active_mask_t,
            max_distance=max_distance_t,
            interpolation=self.biased_grid_lookup_mode,
        )
        cell_rgb_t = self._apply_biased_rgb_runtime_scale(
            cell_rgb_t,
            radius_compensation_t_override=radius_compensation_t_override,
        )
        cell_rgb_t = self._apply_one_mc_channel_rgb_estimator(cell_rgb_t, channel_idx_t, channel_prob_t)
        return dirs_t, q_t, cell_rgb_t, channel_idx_t

    def _pdf_and_cellrgb_biased_one_mc_channel_for_dir(
        self,
        point: torch.Tensor,
        dirs_world: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        channel_idx_t: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        point_t = point.to(device=self.device, dtype=torch.float32)
        n = int(point_t.shape[0])
        if n == 0:
            return (
                torch.zeros((0,), device=self.device, dtype=torch.float32),
                torch.zeros((0, 3), device=self.device, dtype=torch.float32),
            )
        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
            if int(active_mask_t.shape[0]) != n:
                raise ValueError(
                    "active_mask length mismatch in _pdf_and_cellrgb_biased_one_mc_channel_for_dir: "
                    f"got {active_mask_t.shape[0]}, expected {n}."
                )
        channel_idx_t = self._normalize_one_mc_channel_idx(
            channel_idx_t,
            n,
            context="_pdf_and_cellrgb_biased_one_mc_channel_for_dir",
        )
        channel_prob_t = self._one_mc_channel_prob_for_indices(channel_idx_t, dtype=point_t.dtype)

        center_input = center_t_override if center_t_override is not None else self.center
        center_t = self.importance_sampler._prepare_center(center_input, n=n, dtype=point_t.dtype)
        radius_t = radius_t_override if radius_t_override is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t, radius_t=radius_t, max_distance_t=max_distance_t)
        mass_grid = self._one_mc_channel_biased_mass_grid(
            rgb_map,
            theta_c,
            channel_idx_t,
            active_mask_t,
        )
        q_t, cell_rgb_t = self.importance_sampler.pdf_and_cellrgb_biased_for_dir_from_mass_grid(
            point_t,
            dirs_world,
            center=center_t,
            radius=radius_t,
            mass_grid=mass_grid,
            rgb_map=rgb_map,
            active_mask=active_mask_t,
            max_distance=max_distance_t,
            interpolation=self.biased_grid_lookup_mode,
        )
        cell_rgb_t = self._apply_biased_rgb_runtime_scale(
            cell_rgb_t,
            radius_compensation_t_override=radius_compensation_t_override,
        )
        cell_rgb_t = self._apply_one_mc_channel_rgb_estimator(cell_rgb_t, channel_idx_t, channel_prob_t)
        return q_t, cell_rgb_t

    def _sample_rgb_biased_bsdf_weighted_dirs_pdf_radiance(
        self,
        si_ref: mi.SurfaceInteraction3f,
        ray_ref: mi.Ray3f,
        bsdf_ctx: mi.BSDFContext,
        active_mask_t: torch.Tensor,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        point_t = self._dr_to_torch(si_ref.p, label="biased_bsdf_sample_point").swapaxes(0, 1).float()
        n = int(point_t.shape[0])
        if n == 0:
            empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
            empty_rgb = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            return empty_vec, empty_pdf, empty_rgb
        center_input = center_t_override if center_t_override is not None else self.center
        center_t = self.importance_sampler._prepare_center(center_input, n=n, dtype=point_t.dtype)
        active_mask_t = active_mask_t.to(device=self.device, dtype=torch.bool).reshape(-1)
        radius_t = radius_t_override if radius_t_override is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t, radius_t=radius_t, max_distance_t=max_distance_t)
        mass_grid = self._bsdf_weighted_biased_mass_grid(
            si_ref,
            ray_ref,
            bsdf_ctx,
            point_t,
            center_t,
            radius_t,
            rgb_map,
            theta_c,
            active_mask_t,
        )
        return self.importance_sampler.sample_rgb_biased_dirs_pdf_radiance_from_mass_grid(
            point_t,
            center=center_t,
            radius=radius_t,
            mass_grid=mass_grid,
            rgb_map=rgb_map,
            active_mask=active_mask_t,
            max_distance=max_distance_t,
            interpolation=self.biased_grid_lookup_mode,
        )

    def _sample_rgb_biased_cos_weighted_dirs_pdf_radiance(
        self,
        si_ref: mi.SurfaceInteraction3f,
        active_mask_t: torch.Tensor,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        point_t = self._dr_to_torch(si_ref.p, label="biased_cos_sample_point").swapaxes(0, 1).float()
        n = int(point_t.shape[0])
        if n == 0:
            empty_vec = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            empty_pdf = torch.zeros((0,), device=self.device, dtype=torch.float32)
            empty_rgb = torch.zeros((0, 3), device=self.device, dtype=torch.float32)
            return empty_vec, empty_pdf, empty_rgb
        center_input = center_t_override if center_t_override is not None else self.center
        center_t = self.importance_sampler._prepare_center(center_input, n=n, dtype=point_t.dtype)
        active_mask_t = active_mask_t.to(device=self.device, dtype=torch.bool).reshape(-1)
        radius_t = radius_t_override if radius_t_override is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t, radius_t=radius_t, max_distance_t=max_distance_t)
        mass_grid = self._cos_weighted_biased_mass_grid(
            si_ref,
            point_t,
            center_t,
            radius_t,
            rgb_map,
            theta_c,
            active_mask_t,
        )
        return self.importance_sampler.sample_rgb_biased_dirs_pdf_radiance_from_mass_grid(
            point_t,
            center=center_t,
            radius=radius_t,
            mass_grid=mass_grid,
            rgb_map=rgb_map,
            active_mask=active_mask_t,
            max_distance=max_distance_t,
            interpolation=self.biased_grid_lookup_mode,
        )

    def _pdf_and_cellrgb_biased_bsdf_weighted_for_dir(
        self,
        si_ref: mi.SurfaceInteraction3f,
        ray_ref: mi.Ray3f,
        dirs_world: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        bsdf_ctx: mi.BSDFContext,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        point_t = self._dr_to_torch(si_ref.p, label="biased_bsdf_pdf_point").swapaxes(0, 1).float()
        n = int(point_t.shape[0])
        if n == 0:
            return (
                torch.zeros((0,), device=self.device, dtype=torch.float32),
                torch.zeros((0, 3), device=self.device, dtype=torch.float32),
            )
        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)

        center_input = center_t_override if center_t_override is not None else self.center
        center_t = self.importance_sampler._prepare_center(center_input, n=n, dtype=point_t.dtype)
        radius_t = radius_t_override if radius_t_override is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t, radius_t=radius_t, max_distance_t=max_distance_t)
        mass_grid = self._bsdf_weighted_biased_mass_grid(
            si_ref,
            ray_ref,
            bsdf_ctx,
            point_t,
            center_t,
            radius_t,
            rgb_map,
            theta_c,
            active_mask_t,
        )
        q_t, cell_rgb_t = self.importance_sampler.pdf_and_cellrgb_biased_for_dir_from_mass_grid(
            point_t,
            dirs_world,
            center=center_t,
            radius=radius_t,
            mass_grid=mass_grid,
            rgb_map=rgb_map,
            active_mask=active_mask_t,
            max_distance=max_distance_t,
            interpolation=self.biased_grid_lookup_mode,
        )
        cell_rgb_t = self._apply_biased_rgb_runtime_scale(
            cell_rgb_t,
            radius_compensation_t_override=radius_compensation_t_override,
        )
        cell_rgb_t = self._apply_biased_luminance_rgb_estimator(cell_rgb_t)
        return q_t, cell_rgb_t

    def _pdf_and_cellrgb_biased_cos_weighted_for_dir(
        self,
        si_ref: mi.SurfaceInteraction3f,
        dirs_world: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        center_t_override: torch.Tensor | None = None,
        radius_t_override: torch.Tensor | None = None,
        max_distance_t_override: torch.Tensor | None = None,
        radius_compensation_t_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        point_t = self._dr_to_torch(si_ref.p, label="biased_cos_pdf_point").swapaxes(0, 1).float()
        n = int(point_t.shape[0])
        if n == 0:
            return (
                torch.zeros((0,), device=self.device, dtype=torch.float32),
                torch.zeros((0, 3), device=self.device, dtype=torch.float32),
            )
        if active_mask is None:
            active_mask_t = torch.ones((n,), device=self.device, dtype=torch.bool)
        else:
            active_mask_t = active_mask.to(device=self.device, dtype=torch.bool).reshape(-1)

        center_input = center_t_override if center_t_override is not None else self.center
        center_t = self.importance_sampler._prepare_center(center_input, n=n, dtype=point_t.dtype)
        radius_t = radius_t_override if radius_t_override is not None else torch.full((n,), float(self.emitter_radius), device=self.device, dtype=point_t.dtype)
        max_distance_t = max_distance_t_override if max_distance_t_override is not None else torch.full((n,), float(self.max_distance), device=self.device, dtype=point_t.dtype)
        rgb_map, theta_c = self._predict_biased_rgb_map_for_points(point_t, center_t, radius_t=radius_t, max_distance_t=max_distance_t)
        mass_grid = self._cos_weighted_biased_mass_grid(
            si_ref,
            point_t,
            center_t,
            radius_t,
            rgb_map,
            theta_c,
            active_mask_t,
        )
        q_t, cell_rgb_t = self.importance_sampler.pdf_and_cellrgb_biased_for_dir_from_mass_grid(
            point_t,
            dirs_world,
            center=center_t,
            radius=radius_t,
            mass_grid=mass_grid,
            rgb_map=rgb_map,
            active_mask=active_mask_t,
            max_distance=max_distance_t,
            interpolation=self.biased_grid_lookup_mode,
        )
        cell_rgb_t = self._apply_biased_rgb_runtime_scale(
            cell_rgb_t,
            radius_compensation_t_override=radius_compensation_t_override,
        )
        cell_rgb_t = self._apply_biased_luminance_rgb_estimator(cell_rgb_t)
        return q_t, cell_rgb_t

    def _is_custom_emitter_hit(
        self,
        emitter: mi.EmitterPtr,
        si: mi.SurfaceInteraction3f,
        active: mi.Bool,
    ) -> mi.Bool:
        active = mi.Bool(active)
        if any(p is not None for p in self._custom_shape_ptrs_list):
            return active & si.is_valid() & self._is_custom_shape_dr(si.shape)
        return active & self._is_custom_emitter_dr(emitter)

    def _is_custom_direction_sample(
        self,
        ds: mi.DirectionSample3f,
        active: mi.Bool,
    ) -> mi.Bool:
        active = mi.Bool(active)
        return active & self._is_custom_emitter_dr(ds.emitter)

    def _sample_emitter_default_path(
        self,
        scene,
        si,
        sampler,
        emitter: mi.EmitterPtr,
        w_em_sel: mi.Float,
        emitter_sel_pdf: mi.Float,
        is_learned: mi.Bool,
        *,
        test_visibility: bool,
        active: mi.Bool,
        apply_learned_emission: bool = True,
    ) -> tuple[mi.DirectionSample3f, mi.Color3f, list[mi.Color3f] | None]:
        active = active & si.is_valid()
        ds, spec = emitter.sample_direction(si, sampler.next_2d(), active)
        ds.pdf *= emitter_sel_pdf
        spec *= w_em_sel

        active_vis = active & (ds.pdf != 0.0)
        if test_visibility:
            shadow_ray = si.spawn_ray_to(ds.p)
            occluded = scene.ray_test(shadow_ray, active_vis)
            ds.pdf = dr.select(occluded, 0.0, ds.pdf)
            spec = dr.select(occluded, 0.0, spec)

        component_weights = None
        if (not self._has_learned_emission()) or (not apply_learned_emission):
            return ds, spec, component_weights

        support_mask = self._mask_points_on_emitter_support(ds.p, active)
        bbox_mask = self._mask_points_in_student_bbox(ds.p, active)
        combined_valid = support_mask & bbox_mask
        mask = active & is_learned & (ds.pdf != 0.0) & combined_valid
        if (not self._warned_invalid_eval_points) and bool(dr.any(active & is_learned & (ds.pdf != 0.0) & (~combined_valid))):
            print(
                "[Warn] Skipping learned-emission eval for sampled points outside emitter support; "
                "falling back to Mitsuba emitter.eval for those lanes."
            )
            self._warned_invalid_eval_points = True
        idx_learned, n_learned = self._safe_compress(mask)

        if n_learned == 0:
            return ds, spec, component_weights

        idx_learned_active = dr.gather(mi.Bool, mask, idx_learned)
        if not bool(dr.any(idx_learned_active)):
            return ds, spec, component_weights

        ds_l = dr.gather(mi.DirectionSample3f, ds, idx_learned)
        p = self._dr_to_torch(ds_l.p, label="default_emitter_p").swapaxes(0, 1)
        d_ref_to_hit = self._dr_to_torch(ds_l.d, label="default_emitter_d_raw").swapaxes(0, 1)
        world_dirs = self._appearance_query_dirs_from_forward(d_ref_to_hit)
        ref_dist = self._dr_to_torch(ds_l.dist, label="default_emitter_dist").reshape(-1, 1)
        ray_origin_t = p - d_ref_to_hit * ref_dist
        n = self._dr_to_torch(ds_l.n, label="default_emitter_n").swapaxes(0, 1)
        active_t = self._dr_to_torch(idx_learned_active, label="default_emitter_active").bool()
        instance_idx_t = self._instance_idx_torch_from_emitter(ds_l.emitter)

        rad_t, component_tensors = self._eval_learned_outputs(
            p,
            world_dirs,
            n,
            source="sample_emitter_default",
            si_like=ds_l,
            return_components=self._should_output_teacher_components(),
            active_mask=active_t,
            assume_valid_inputs=True,
            instance_idx_t=instance_idx_t,
            ray_origin_t=ray_origin_t,
        )

        rad_dr = Array3f(rad_t.swapaxes(0, 1))
        em_pdf = emitter.pdf_direction(si, ds, mask)

        rad_dr_full = dr.zeros(mi.Color3f, dr.width(ds))
        dr.scatter(rad_dr_full.x, rad_dr[0], idx_learned, idx_learned_active)
        dr.scatter(rad_dr_full.y, rad_dr[1], idx_learned, idx_learned_active)
        dr.scatter(rad_dr_full.z, rad_dr[2], idx_learned, idx_learned_active)
        rad_dr_full *= dr.select(em_pdf > 0.0, w_em_sel / em_pdf, 0.0)

        spec = dr.select(mask, rad_dr_full, spec)

        if component_tensors is not None:
            component_weights = []
            for comp_t in component_tensors:
                comp_dr = Array3f(comp_t.swapaxes(0, 1))
                comp_full = dr.zeros(mi.Color3f, dr.width(ds))
                dr.scatter(comp_full.x, comp_dr[0], idx_learned, idx_learned_active)
                dr.scatter(comp_full.y, comp_dr[1], idx_learned, idx_learned_active)
                dr.scatter(comp_full.z, comp_dr[2], idx_learned, idx_learned_active)
                comp_full *= dr.select(em_pdf > 0.0, w_em_sel / em_pdf, 0.0)
                comp_full = dr.select(mask, comp_full, spec)
                component_weights.append(comp_full)

        return ds, spec, component_weights

    def _sample_emitter_custom_directional_path(
        self,
        scene,
        si,
        ray: mi.Ray3f,
        bsdf_ctx: mi.BSDFContext,
        w_em_sel: mi.Float,
        emitter_sel_pdf: mi.Float,
        *,
        active_custom: mi.Bool,
        selected_emitter: mi.EmitterPtr | None = None,
    ) -> tuple[
        mi.DirectionSample3f | None,
        mi.UInt32 | None,
        mi.Color3f,
        mi.Float,
        list[mi.Color3f] | None,
    ]:
        active_custom = active_custom & si.is_valid()
        width = dr.width(active_custom)
        spec_custom_full = dr.zeros(mi.Color3f, width)
        pdf_custom_full = dr.zeros(mi.Float, width)
        component_custom_full = None
        ds_hit = None
        idx_hit_global = None

        idx_custom, n_custom = self._safe_compress(active_custom)
        if n_custom == 0:
            return ds_hit, idx_hit_global, spec_custom_full, pdf_custom_full, component_custom_full
        idx_custom_active = dr.gather(mi.Bool, active_custom, idx_custom)

        if self._should_output_teacher_components():
            component_custom_full = [dr.zeros(mi.Color3f, width) for _ in range(4)]

        si_custom = dr.gather(mi.SurfaceInteraction3f, si, idx_custom)
        w_em_sel_custom = dr.gather(mi.Float, w_em_sel, idx_custom)
        em_pmf_custom = dr.gather(mi.Float, emitter_sel_pdf, idx_custom)
        ref_pos_t = self._dr_to_torch(si_custom.p, label="custom_proposal_ref_pos").swapaxes(0, 1)
        custom_active_t = self._dr_to_torch(idx_custom_active, label="custom_proposal_active").bool()
        instance_idx_dr = None
        instance_idx_t = None
        instance_center_t = None
        instance_radius_t = None
        instance_max_distance_t = None
        instance_radius_compensation_t = None
        if selected_emitter is not None:
            emitter_custom = dr.gather(mi.EmitterPtr, selected_emitter, idx_custom)
            instance_idx_dr = self._resolve_instance_idx_from_emitter(emitter_custom)
            instance_idx_t = self._dr_to_torch(mi.Int32(instance_idx_dr), label="custom_proposal_instance_idx").long()
            instance_center_t = self._gather_center_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
            instance_radius_t = self._gather_radius_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
            instance_max_distance_t = self._gather_max_distance_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
            instance_radius_compensation_t = self._gather_radius_compensation_torch(
                instance_idx_t,
                n=int(ref_pos_t.shape[0]),
                dtype=ref_pos_t.dtype,
            )
        if self._uses_biased_rgb_discrete_estimator():
            if component_custom_full is not None:
                raise RuntimeError(
                    "Biased RGB discrete importance sampling does not support teacher component outputs."
                )
            if self._uses_bsdf_weighted_biased_rgb_discrete_estimator():
                ray_custom = dr.gather(mi.Ray3f, ray, idx_custom)
                prop_dirs_t, prop_q_t, cell_rgb_t = self._sample_rgb_biased_bsdf_weighted_dirs_pdf_radiance(
                    si_custom,
                    ray_custom,
                    bsdf_ctx,
                    custom_active_t,
                    center_t_override=instance_center_t,
                    radius_t_override=instance_radius_t,
                    max_distance_t_override=instance_max_distance_t,
                )
                cell_rgb_t = self._apply_biased_rgb_runtime_scale(
                    cell_rgb_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
                cell_rgb_t = self._apply_biased_luminance_rgb_estimator(cell_rgb_t)
            elif self._uses_cos_weighted_biased_rgb_discrete_estimator():
                prop_dirs_t, prop_q_t, cell_rgb_t = self._sample_rgb_biased_cos_weighted_dirs_pdf_radiance(
                    si_custom,
                    custom_active_t,
                    center_t_override=instance_center_t,
                    radius_t_override=instance_radius_t,
                    max_distance_t_override=instance_max_distance_t,
                )
                cell_rgb_t = self._apply_biased_rgb_runtime_scale(
                    cell_rgb_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
                cell_rgb_t = self._apply_biased_luminance_rgb_estimator(cell_rgb_t)
            elif self._uses_one_mc_channel_biased_rgb_discrete_estimator():
                prop_dirs_t, prop_q_t, cell_rgb_t, _channel_idx_t = (
                    self._sample_rgb_biased_one_mc_channel_dirs_pdf_radiance_for_points(
                        ref_pos_t,
                        active_mask_t=custom_active_t,
                        center_t_override=instance_center_t,
                        radius_t_override=instance_radius_t,
                        max_distance_t_override=instance_max_distance_t,
                        radius_compensation_t_override=instance_radius_compensation_t,
                    )
                )
            else:
                prop_dirs_t, prop_q_t, cell_rgb_t = self.importance_sampler.sample_rgb_biased_dirs_pdf_radiance(
                    ref_pos_t,
                    center=(instance_center_t if instance_center_t is not None else self.center),
                    radius=(instance_radius_t if instance_radius_t is not None else self.emitter_radius),
                    max_distance=(instance_max_distance_t if instance_max_distance_t is not None else self.max_distance),
                    active_mask=custom_active_t,
                    interpolation=self.biased_grid_lookup_mode,
                )
                cell_rgb_t = self._apply_biased_rgb_runtime_scale(
                    cell_rgb_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
                cell_rgb_t = self._apply_biased_luminance_rgb_estimator(cell_rgb_t)
            if not bool(torch.all(custom_active_t)):
                prop_q_t = prop_q_t.clone()
                prop_q_t[~custom_active_t] = 0.0
                cell_rgb_t = cell_rgb_t.clone()
                cell_rgb_t[~custom_active_t] = 0.0
            prop_q = _torch_scalar_to_dr(prop_q_t)
            prop_dirs_mi = mi.Vector3f(Array3f(prop_dirs_t.swapaxes(0, 1)))

            active_prop = idx_custom_active & (prop_q > 0.0)
            ds_hit_all = self._build_synthetic_direction_sample(si_custom, prop_dirs_mi)

            shadow_eps = max(1e-5, 1e-4 * float(self.emitter_radius))
            if instance_idx_dr is not None:
                entry_t_raw = self._ray_entry_distance_to_instance_support(si_custom.p, prop_dirs_mi, instance_idx_dr, active_prop)
            else:
                entry_t_raw = self._ray_entry_distance_to_emitter_support(si_custom.p, prop_dirs_mi, active_prop)
            entry_valid = active_prop & (entry_t_raw > 0.0)
            entry_t = dr.maximum(entry_t_raw - shadow_eps, shadow_eps)
            shadow_target = si_custom.p + prop_dirs_mi * entry_t
            shadow_ray = si_custom.spawn_ray_to(shadow_target)
            occluded = scene.ray_test(shadow_ray, entry_valid)
            visible_hit = entry_valid & ~occluded

            ds_hit_all.p = shadow_target
            ds_hit_all.dist = entry_t

            idx_hit_local, n_hit = self._safe_compress(visible_hit)
            if n_hit == 0:
                return ds_hit, idx_hit_global, spec_custom_full, pdf_custom_full, component_custom_full
            idx_hit_active = dr.gather(mi.Bool, visible_hit, idx_hit_local)

            q_hit = dr.gather(mi.Float, prop_q, idx_hit_local)
            w_sel_hit = dr.gather(mi.Float, w_em_sel_custom, idx_hit_local)
            em_pmf_hit = dr.gather(mi.Float, em_pmf_custom, idx_hit_local)
            ds_hit = dr.gather(mi.DirectionSample3f, ds_hit_all, idx_hit_local)

            idx_hit_global = dr.gather(mi.UInt32, idx_custom, idx_hit_local)
            idx_hit_local_t = self._dr_to_torch(mi.Int32(idx_hit_local), label="biased_hit_local_idx").long()
            rgb_hit_t = cell_rgb_t[idx_hit_local_t]
            rgb_hit_dr = Array3f(rgb_hit_t.swapaxes(0, 1))

            weight_hit = dr.select(idx_hit_active & (q_hit > 0.0), w_sel_hit / q_hit, 0.0)
            spec_hit = mi.Color3f(rgb_hit_dr) * weight_hit
            pdf_hit = dr.select(idx_hit_active, q_hit * em_pmf_hit, 0.0)

            dr.scatter(spec_custom_full.x, spec_hit.x, idx_hit_global, idx_hit_active)
            dr.scatter(spec_custom_full.y, spec_hit.y, idx_hit_global, idx_hit_active)
            dr.scatter(spec_custom_full.z, spec_hit.z, idx_hit_global, idx_hit_active)
            dr.scatter(pdf_custom_full, pdf_hit, idx_hit_global, idx_hit_active)
            return ds_hit, idx_hit_global, spec_custom_full, pdf_custom_full, component_custom_full

        prop_dirs_t, prop_q_t = self._sample_custom_directional_dirs_and_pdf(
            ref_pos_t,
            active_mask=custom_active_t,
            center_t_override=instance_center_t,
            radius_t_override=instance_radius_t,
            max_distance_t_override=instance_max_distance_t,
        )
        if not bool(torch.all(custom_active_t)):
            prop_q_t = prop_q_t.clone()
            prop_q_t[~custom_active_t] = 0.0
        prop_q = _torch_scalar_to_dr(prop_q_t)
        prop_dirs_dr = Array3f(prop_dirs_t.swapaxes(0, 1))

        ray_custom = si_custom.spawn_ray(mi.Vector3f(prop_dirs_dr))
        si_hit = scene.ray_intersect(ray_custom, mi.Bool(prop_q > 0.0))
        hit_valid = si_hit.is_valid()
        hit_emitter = si_hit.emitter(scene, hit_valid)
        if any(p is not None for p in self._custom_shape_ptrs_list):
            hit_custom = hit_valid & self._is_custom_shape_dr(si_hit.shape) & (prop_q > 0.0)
        else:
            hit_custom = hit_valid & self._is_custom_emitter_dr(hit_emitter) & (prop_q > 0.0)
        # Multi-instance: proposal pdf and emitter PMF correspond to the *selected*
        # instance. If the ray hits a different custom instance (overlap/occlusion),
        # treating it as a valid sample biases the estimator (cross-counts contribution
        # of one instance under another's proposal density). Restrict to same-instance
        # hits so the rejected lanes are correctly weighted as zero.
        if instance_idx_dr is not None:
            if any(p is not None for p in self._custom_shape_ptrs_list):
                hit_inst = self._resolve_instance_idx_from_shape(si_hit.shape)
            else:
                hit_inst = self._resolve_instance_idx_from_emitter(hit_emitter)
            hit_custom &= (hit_inst == instance_idx_dr)
        hit_custom &= idx_custom_active

        ds_custom = mi.DirectionSample3f(scene, si=si_hit, ref=si_custom)
        idx_hit_local, n_hit = self._safe_compress(hit_custom)
        if n_hit == 0:
            return ds_hit, idx_hit_global, spec_custom_full, pdf_custom_full, component_custom_full
        idx_hit_active = dr.gather(mi.Bool, hit_custom, idx_hit_local)

        ds_hit = dr.gather(mi.DirectionSample3f, ds_custom, idx_hit_local)
        q_hit = dr.gather(mi.Float, prop_q, idx_hit_local)
        w_sel_hit = dr.gather(mi.Float, w_em_sel_custom, idx_hit_local)
        em_pmf_hit = dr.gather(mi.Float, em_pmf_custom, idx_hit_local)

        p_hit_t = self._dr_to_torch(ds_hit.p, label="custom_hit_p").swapaxes(0, 1)
        d_ref_to_hit_t = self._dr_to_torch(ds_hit.d, label="custom_hit_d_raw").swapaxes(0, 1)
        d_hit_t = self._appearance_query_dirs_from_forward(d_ref_to_hit_t)
        hit_dist_t = self._dr_to_torch(ds_hit.dist, label="custom_hit_dist").reshape(-1, 1)
        ray_origin_t = p_hit_t - d_ref_to_hit_t * hit_dist_t
        n_hit_t = self._dr_to_torch(ds_hit.n, label="custom_hit_n").swapaxes(0, 1)
        si_hit_l = dr.gather(mi.SurfaceInteraction3f, si_hit, idx_hit_local)
        instance_idx_t = self._instance_idx_torch_from_shape(si_hit_l.shape)
        eval_hit_pos_t = p_hit_t
        eval_hit_n_t = n_hit_t
        eval_hit_active_t = self._dr_to_torch(idx_hit_active, label="custom_hit_active").bool()
        if self.geometry_cull:
            shell_input_active_t = eval_hit_active_t
            eval_hit_pos_t, eval_hit_n_t, shell_valid_t = self._remap_hit_to_shell_torch(
                ray_origin_t,
                d_ref_to_hit_t,
                instance_idx_t=instance_idx_t,
            )
            eval_hit_active_t = shell_input_active_t & shell_valid_t
            if (not self._warned_geometry_cull_shell_miss) and bool(torch.any(shell_input_active_t & (~shell_valid_t))):
                print(
                    "[Warn] geometry_cull shell remap failed for some NEE-hit lanes; returning zero radiance there."
                )
                self._warned_geometry_cull_shell_miss = True
        rad_t, component_tensors = self._eval_learned_outputs(
            eval_hit_pos_t,
            d_hit_t,
            eval_hit_n_t,
            source="sample_emitter_is",
            si_like=ds_hit,
            return_components=component_custom_full is not None,
            active_mask=eval_hit_active_t,
            assume_valid_inputs=True,
            instance_idx_t=instance_idx_t,
            ray_origin_t=ray_origin_t,
        )

        rad_dr = Array3f(rad_t.swapaxes(0, 1))
        weight_hit = dr.select(idx_hit_active & (q_hit > 0.0), w_sel_hit / q_hit, 0.0)
        spec_hit = mi.Color3f(rad_dr) * weight_hit
        pdf_hit = dr.select(idx_hit_active, q_hit * em_pmf_hit, 0.0)
        idx_hit_global = dr.gather(mi.UInt32, idx_custom, idx_hit_local)

        dr.scatter(spec_custom_full.x, spec_hit.x, idx_hit_global, idx_hit_active)
        dr.scatter(spec_custom_full.y, spec_hit.y, idx_hit_global, idx_hit_active)
        dr.scatter(spec_custom_full.z, spec_hit.z, idx_hit_global, idx_hit_active)
        dr.scatter(pdf_custom_full, pdf_hit, idx_hit_global, idx_hit_active)

        if component_custom_full is not None and component_tensors is not None:
            for comp_idx, comp_t in enumerate(component_tensors):
                comp_dr = Array3f(comp_t.swapaxes(0, 1))
                comp_hit = mi.Color3f(comp_dr) * weight_hit
                dr.scatter(component_custom_full[comp_idx].x, comp_hit.x, idx_hit_global, idx_hit_active)
                dr.scatter(component_custom_full[comp_idx].y, comp_hit.y, idx_hit_global, idx_hit_active)
                dr.scatter(component_custom_full[comp_idx].z, comp_hit.z, idx_hit_global, idx_hit_active)

        return ds_hit, idx_hit_global, spec_custom_full, pdf_custom_full, component_custom_full

    def sample_emitter_manually(
        self,
        scene,
        si,
        sampler,
        test_visibility=True,
        active=True,
        ray: mi.Ray3f | None = None,
        bsdf_ctx: mi.BSDFContext | None = None,
    ):
        if self._uses_bsdf_weighted_biased_rgb_discrete_estimator() and (ray is None or bsdf_ctx is None):
            raise RuntimeError("biased_bsdf_weighted NEE requires ray and bsdf_ctx.")
        active_surface = mi.Bool(active) & si.is_valid()
        if (
            self._uses_custom_directional_proposal()
            and bool(getattr(self, "_single_custom_emitter", False))
        ):
            width = dr.width(active_surface)
            w_em_sel_full = dr.full(mi.Float, 1.0, width)
            emitter_pdf_full = dr.full(mi.Float, 1.0, width)
            ds = dr.zeros(mi.DirectionSample3f, width)
            spec = dr.zeros(mi.Color3f, width)
            component_weights = None

            ds_hit_custom, idx_hit_custom, spec_custom_full, pdf_custom_full, component_custom_full = (
                self._sample_emitter_custom_directional_path(
                    scene,
                    si,
                    ray,
                    bsdf_ctx,
                    w_em_sel_full,
                    emitter_pdf_full,
                    active_custom=active_surface,
                    selected_emitter=None,
                )
            )

            if (ds_hit_custom is not None) and (idx_hit_custom is not None):
                self._scatter_direction_sample_fields(ds, ds_hit_custom, idx_hit_custom)

            ds.pdf = pdf_custom_full
            spec = spec_custom_full

            if component_custom_full is not None:
                component_weights = [comp_full for comp_full in component_custom_full]
            return ds, spec, component_weights

        idx, w_em_sel, _sample_x_re = scene.sample_emitter(sampler.next_1d(), active_surface)
        emitter = dr.gather(mi.EmitterPtr, scene.emitters_dr(), idx)
        emitter_sel_pdf = scene.pdf_emitter(idx, active_surface)

        is_learned = mi.Bool(False)
        if self._has_learned_emission() or self._uses_biased_rgb_discrete_estimator():
            is_learned = self._is_custom_emitter_dr(emitter)

        if not self._uses_custom_directional_proposal():
            return self._sample_emitter_default_path(
                scene,
                si,
                sampler,
                emitter,
                w_em_sel,
                emitter_sel_pdf,
                is_learned,
                test_visibility=test_visibility,
                active=active_surface,
            )

        mask_custom = active_surface & is_learned
        mask_noncustom = active_surface & ~mask_custom

        _idx_noncustom, n_noncustom = self._safe_compress(mask_noncustom)
        if n_noncustom > 0:
            ds, spec, component_weights = self._sample_emitter_default_path(
                scene,
                si,
                sampler,
                emitter,
                w_em_sel,
                emitter_sel_pdf,
                is_learned,
                test_visibility=test_visibility,
                active=mask_noncustom,
                apply_learned_emission=False,
            )
        else:
            width = dr.width(w_em_sel)
            ds = dr.zeros(mi.DirectionSample3f, width)
            spec = dr.zeros(mi.Color3f, width)
            component_weights = None

        _idx_custom, n_custom_is = self._safe_compress(mask_custom)
        if n_custom_is == 0:
            return ds, spec, component_weights

        # In mixed-emitter scenes, default-path sampling is executed only on
        # non-custom lanes. Explicitly clear custom lanes so they never carry
        # undefined direction-sample payload into downstream BSDF eval code.
        self._sanitize_direction_sample_lanes(ds, mask_custom)

        ds_hit_custom, idx_hit_custom, spec_custom_full, pdf_custom_full, component_custom_full = (
            self._sample_emitter_custom_directional_path(
                scene,
                si,
                ray,
                bsdf_ctx,
                w_em_sel,
                emitter_sel_pdf,
                active_custom=mask_custom,
                selected_emitter=emitter,
            )
        )

        if (ds_hit_custom is not None) and (idx_hit_custom is not None):
            self._scatter_direction_sample_fields(ds, ds_hit_custom, idx_hit_custom)

        ds.pdf = dr.select(mask_custom, pdf_custom_full, ds.pdf)
        spec = dr.select(mask_custom, spec_custom_full, spec)

        if component_custom_full is not None:
            component_weights = []
            for comp_full in component_custom_full:
                component_weights.append(dr.select(mask_custom, comp_full, spec))

        return ds, spec, component_weights

    def pdf_emitter_direction_manually(
        self,
        scene,
        ref,
        ds,
        active=True,
        ray_ref: mi.Ray3f | None = None,
        bsdf_ctx: mi.BSDFContext | None = None,
        biased_one_mc_channel_idx_t: torch.Tensor | None = None,
    ):
        """
        Manual version of:
            scene.pdf_emitter_direction(ref, ds, active)

        Returns full NEE PDF in solid angle:
            ds.emitter.pdf_direction(ref, ds) * p(select ds.emitter)
        """
        active = mi.Bool(active)

        emitter_active = self._mask_has_emitter_ptr(ds.emitter, active)
        p_dir = ds.emitter.pdf_direction(ref, ds, emitter_active)
        p_dir = dr.select(emitter_active, p_dir, mi.Float(0.0))
        if self._uses_custom_directional_proposal() and hasattr(self, "_custom_emitter_ptr"):
            is_custom = self._is_custom_direction_sample(ds, emitter_active)
            idx_custom, n_custom_pdf = self._safe_compress(is_custom)
            if n_custom_pdf > 0:
                ref_custom = dr.gather(mi.SurfaceInteraction3f, ref, idx_custom)
                ds_custom = dr.gather(mi.DirectionSample3f, ds, idx_custom)
                idx_custom_active = dr.gather(mi.Bool, is_custom, idx_custom)
                active_t = self._dr_to_torch(idx_custom_active, label="pdf_custom_active").bool()
                ref_pos_t = None
                dir_t = None
                if bool(torch.any(active_t)):
                    if ref_pos_t is None:
                        ref_pos_t = self._dr_to_torch(ref_custom.p, label="pdf_custom_ref_pos").swapaxes(0, 1)
                    if dir_t is None:
                        dir_t = self._dr_to_torch(ds_custom.d, label="pdf_custom_dir").swapaxes(0, 1)
                    instance_idx_t = self._instance_idx_torch_from_emitter(ds_custom.emitter)
                    instance_center_t = self._gather_center_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
                    instance_radius_t = self._gather_radius_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
                    instance_max_distance_t = self._gather_max_distance_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
                    instance_radius_compensation_t = self._gather_radius_compensation_torch(
                        instance_idx_t,
                        n=int(ref_pos_t.shape[0]),
                        dtype=ref_pos_t.dtype,
                    )
                    if self._uses_biased_rgb_discrete_estimator():
                        if self._uses_bsdf_weighted_biased_rgb_discrete_estimator():
                            if ray_ref is None or bsdf_ctx is None:
                                raise RuntimeError("biased_bsdf_weighted PDF requires ray_ref and bsdf_ctx.")
                            ray_custom = dr.gather(mi.Ray3f, ray_ref, idx_custom)
                            q_t, _cell_rgb_t = self._pdf_and_cellrgb_biased_bsdf_weighted_for_dir(
                                ref_custom,
                                ray_custom,
                                dir_t,
                                active_mask=active_t,
                                bsdf_ctx=bsdf_ctx,
                                center_t_override=instance_center_t,
                                radius_t_override=instance_radius_t,
                                max_distance_t_override=instance_max_distance_t,
                                radius_compensation_t_override=instance_radius_compensation_t,
                            )
                        elif self._uses_cos_weighted_biased_rgb_discrete_estimator():
                            q_t, _cell_rgb_t = self._pdf_and_cellrgb_biased_cos_weighted_for_dir(
                                ref_custom,
                                dir_t,
                                active_mask=active_t,
                                center_t_override=instance_center_t,
                                radius_t_override=instance_radius_t,
                                max_distance_t_override=instance_max_distance_t,
                                radius_compensation_t_override=instance_radius_compensation_t,
                            )
                        elif self._uses_one_mc_channel_biased_rgb_discrete_estimator():
                            channel_custom_t = self._gather_one_mc_channel_idx(
                                biased_one_mc_channel_idx_t,
                                idx_custom,
                                context="biased_oneMCch PDF",
                            )
                            q_t, _cell_rgb_t = self._pdf_and_cellrgb_biased_one_mc_channel_for_dir(
                                ref_pos_t,
                                dir_t,
                                active_mask=active_t,
                                channel_idx_t=channel_custom_t,
                                center_t_override=instance_center_t,
                                radius_t_override=instance_radius_t,
                                max_distance_t_override=instance_max_distance_t,
                                radius_compensation_t_override=instance_radius_compensation_t,
                            )
                        else:
                            q_t, _cell_rgb_t = self._pdf_and_cellrgb_biased_for_dir(
                                ref_pos_t,
                                dir_t,
                                active_mask=active_t,
                                center_t_override=instance_center_t,
                                radius_t_override=instance_radius_t,
                                max_distance_t_override=instance_max_distance_t,
                                radius_compensation_t_override=instance_radius_compensation_t,
                            )
                    else:
                        q_t = self._pdf_custom_directional_dirs(
                            ref_pos_t,
                            dir_t,
                            active_mask=active_t,
                            center_t_override=instance_center_t,
                            radius_t_override=instance_radius_t,
                            max_distance_t_override=instance_max_distance_t,
                        )
                    q_dir = _torch_scalar_to_dr(q_t)
                    dr.scatter(p_dir, q_dir, idx_custom, idx_custom_active)

        if bool(getattr(self, "_single_custom_emitter", False)):
            return p_dir

        emitters = scene.emitters_dr()

        w_this = mi.Float(0.0)
        w_sum = mi.Float(0.0)
        for e in emitters:
            w = e.sampling_weight()
            w_sum += w
            w_this = dr.select(emitter_active & (e == ds.emitter), w, w_this)

        emitter_pmf = dr.select(w_sum > 0.0, w_this / w_sum, 0.0)

        return p_dir * emitter_pmf

    def _emitter_eval_with_components(
        self,
        emitter: mi.EmitterPtr,
        si: mi.SurfaceInteraction3f,
        active: mi.Bool,
        *,
        remap_geometry_cull_to_shell: bool = False,
    ) -> tuple[mi.Color3f, list[mi.Color3f] | None]:
        self._bridge_add("emitter_eval_calls", 1)
        active = mi.Bool(active)
        base = emitter.eval(si, active)

        component_values = None
        if not self._has_learned_emission():
            return base, component_values

        if any(p is not None for p in self._custom_shape_ptrs_list):
            is_learned = self._is_custom_shape_dr(si.shape)
        else:
            is_learned = self._is_custom_emitter_dr(emitter)
        # Learned-emitter replacement only applies on valid surface hits.
        learned_active = active & si.is_valid()
        if self.geometry_cull and remap_geometry_cull_to_shell:
            mask = learned_active & is_learned
        else:
            support_mask = self._mask_points_on_emitter_support(si.p, learned_active)
            bbox_mask = self._mask_points_in_student_bbox(si.p, learned_active)
            combined_valid = support_mask & bbox_mask
            mask = learned_active & is_learned & combined_valid
            if (not self._warned_invalid_eval_points) and bool(dr.any(learned_active & is_learned & (~combined_valid))):
                print(
                    "[Warn] Skipping learned-emission eval for hit points outside emitter support; "
                    "falling back to Mitsuba emitter.eval for those lanes."
                )
                self._warned_invalid_eval_points = True

        idx, n_idx = self._safe_compress(mask)

        if n_idx == 0:
            return base, component_values

        idx_active = dr.gather(mi.Bool, mask, idx)
        if not bool(dr.any(idx_active)):
            return base, component_values

        si_l = dr.gather(mi.SurfaceInteraction3f, si, idx)
        p = self._dr_to_torch(si_l.p, label="emitter_eval_p").swapaxes(0, 1)
        raw_world_dirs = self._dr_to_torch(si_l.to_world(si_l.wi), label="emitter_eval_dir").swapaxes(0, 1)
        forward_world_dirs = -raw_world_dirs
        world_dirs = self._appearance_query_dirs_from_forward(forward_world_dirs)
        ray_t = self._dr_to_torch(si_l.t, label="emitter_eval_t").reshape(-1, 1)
        ray_origin_t = p - forward_world_dirs * ray_t
        n = self._dr_to_torch(si_l.n, label="emitter_eval_n").swapaxes(0, 1)
        active_t = self._dr_to_torch(idx_active, label="emitter_eval_active").bool()
        instance_idx_t = self._instance_idx_torch_from_shape(si_l.shape)
        eval_pos_t = p
        eval_n_t = n
        eval_active_t = active_t
        if self.geometry_cull and remap_geometry_cull_to_shell:
            eval_pos_t, eval_n_t, shell_valid_t = self._remap_hit_to_shell_torch(
                ray_origin_t,
                forward_world_dirs,
                instance_idx_t=instance_idx_t,
            )
            eval_active_t = active_t & shell_valid_t
            if (not self._warned_geometry_cull_shell_miss) and bool(torch.any(active_t & (~shell_valid_t))):
                print(
                    "[Warn] geometry_cull shell remap failed for some emitter-hit lanes; returning zero radiance there."
                )
                self._warned_geometry_cull_shell_miss = True

        rad_t, component_tensors = self._eval_learned_outputs(
            eval_pos_t,
            world_dirs,
            eval_n_t,
            source="emitter_eval",
            si_like=si_l,
            return_components=self._should_output_teacher_components(),
            active_mask=eval_active_t,
            assume_valid_inputs=True,
            instance_idx_t=instance_idx_t,
            ray_origin_t=ray_origin_t,
        )

        base_default = emitter.eval(si, active)
        rad_dr = Array3f(rad_t.swapaxes(0, 1))
        dr.scatter(base.x, rad_dr[0], idx, idx_active)
        dr.scatter(base.y, rad_dr[1], idx, idx_active)
        dr.scatter(base.z, rad_dr[2], idx, idx_active)

        if component_tensors is not None:
            component_values = []
            for comp_t in component_tensors:
                comp_dr = Array3f(comp_t.swapaxes(0, 1))
                comp_full = mi.Color3f(base_default)
                dr.scatter(comp_full.x, comp_dr[0], idx, idx_active)
                dr.scatter(comp_full.y, comp_dr[1], idx, idx_active)
                dr.scatter(comp_full.z, comp_dr[2], idx, idx_active)
                component_values.append(comp_full)
        return base, component_values

    def _eval_bsdf_hit_emitter_with_biased_override(
        self,
        emitter: mi.EmitterPtr,
        si_ref: mi.SurfaceInteraction3f,
        si_hit: mi.SurfaceInteraction3f,
        ds: mi.DirectionSample3f,
        active: mi.Bool,
        ray_ref: mi.Ray3f | None = None,
        bsdf_ctx: mi.BSDFContext | None = None,
        biased_one_mc_channel_idx_t: torch.Tensor | None = None,
    ) -> tuple[mi.Color3f, list[mi.Color3f] | None]:
        if not self._uses_biased_rgb_discrete_estimator():
            return self._emitter_eval_with_components(emitter, si_hit, active)

        # Under biased RGB IS, NEE and BSDF-hit strategies must estimate the
        # same biased cell-mean integrand for custom-emitter hits.
        custom_hit = self._is_custom_emitter_hit(emitter, si_hit, active)
        emitter_rad, emitter_components = self._emitter_eval_with_components(
            emitter,
            si_hit,
            active & ~custom_hit,
        )
        idx_custom, n_custom_hit = self._safe_compress(custom_hit)
        if n_custom_hit == 0:
            return emitter_rad, emitter_components

        idx_custom_active = dr.gather(mi.Bool, custom_hit, idx_custom)
        if not bool(dr.any(idx_custom_active)):
            return emitter_rad, emitter_components

        ref_custom = dr.gather(mi.SurfaceInteraction3f, si_ref, idx_custom)
        ds_custom = dr.gather(mi.DirectionSample3f, ds, idx_custom)
        active_t = self._dr_to_torch(idx_custom_active, label="bsdf_hit_active").bool()
        ref_pos_t = None
        dir_t = None
        if bool(torch.any(active_t)):
            if ref_pos_t is None:
                ref_pos_t = self._dr_to_torch(ref_custom.p, label="bsdf_hit_ref_pos").swapaxes(0, 1)
            if dir_t is None:
                dir_t = self._dr_to_torch(ds_custom.d, label="bsdf_hit_dir").swapaxes(0, 1)
            instance_idx_t = self._instance_idx_torch_from_emitter(ds_custom.emitter)
            instance_center_t = self._gather_center_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
            instance_radius_t = self._gather_radius_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
            instance_max_distance_t = self._gather_max_distance_torch(instance_idx_t, n=int(ref_pos_t.shape[0]), dtype=ref_pos_t.dtype)
            instance_radius_compensation_t = self._gather_radius_compensation_torch(
                instance_idx_t,
                n=int(ref_pos_t.shape[0]),
                dtype=ref_pos_t.dtype,
            )
            if self._uses_bsdf_weighted_biased_rgb_discrete_estimator():
                if ray_ref is None or bsdf_ctx is None:
                    raise RuntimeError("biased_bsdf_weighted BSDF-hit override requires ray_ref and bsdf_ctx.")
                ray_custom = dr.gather(mi.Ray3f, ray_ref, idx_custom)
                _q_t, cell_rgb_t = self._pdf_and_cellrgb_biased_bsdf_weighted_for_dir(
                    ref_custom,
                    ray_custom,
                    dir_t,
                    active_mask=active_t,
                    bsdf_ctx=bsdf_ctx,
                    center_t_override=instance_center_t,
                    radius_t_override=instance_radius_t,
                    max_distance_t_override=instance_max_distance_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
            elif self._uses_cos_weighted_biased_rgb_discrete_estimator():
                _q_t, cell_rgb_t = self._pdf_and_cellrgb_biased_cos_weighted_for_dir(
                    ref_custom,
                    dir_t,
                    active_mask=active_t,
                    center_t_override=instance_center_t,
                    radius_t_override=instance_radius_t,
                    max_distance_t_override=instance_max_distance_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
            elif self._uses_one_mc_channel_biased_rgb_discrete_estimator():
                channel_custom_t = self._gather_one_mc_channel_idx(
                    biased_one_mc_channel_idx_t,
                    idx_custom,
                    context="biased_oneMCch BSDF-hit override",
                )
                _q_t, cell_rgb_t = self._pdf_and_cellrgb_biased_one_mc_channel_for_dir(
                    ref_pos_t,
                    dir_t,
                    active_mask=active_t,
                    channel_idx_t=channel_custom_t,
                    center_t_override=instance_center_t,
                    radius_t_override=instance_radius_t,
                    max_distance_t_override=instance_max_distance_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
            else:
                _q_t, cell_rgb_t = self._pdf_and_cellrgb_biased_for_dir(
                    ref_pos_t,
                    dir_t,
                    active_mask=active_t,
                    center_t_override=instance_center_t,
                    radius_t_override=instance_radius_t,
                    max_distance_t_override=instance_max_distance_t,
                    radius_compensation_t_override=instance_radius_compensation_t,
                )
            cell_rgb_dr = Array3f(cell_rgb_t.swapaxes(0, 1))
            dr.scatter(emitter_rad.x, cell_rgb_dr[0], idx_custom, idx_custom_active)
            dr.scatter(emitter_rad.y, cell_rgb_dr[1], idx_custom, idx_custom_active)
            dr.scatter(emitter_rad.z, cell_rgb_dr[2], idx_custom, idx_custom_active)

        return emitter_rad, emitter_components

    def _validate_importance_sampling_scene_bounds(self, scene: mi.Scene) -> None:
        if not self._has_learned_importance_sampling():
            return
        if self.emitter_radius <= 0.0:
            raise RuntimeError(
                "[ImportanceSampling][MaxDistance] Invalid emitter_radius for scene bounds check: "
                f"{self.emitter_radius}"
            )
        bbox = scene.bbox()
        bmin = np.array([float(bbox.min.x), float(bbox.min.y), float(bbox.min.z)], dtype=np.float32)
        bmax = np.array([float(bbox.max.x), float(bbox.max.y), float(bbox.max.z)], dtype=np.float32)
        center = self.center[0].detach().cpu().numpy().astype(np.float32)
        corners = np.array(
            [
                [bmin[0], bmin[1], bmin[2]],
                [bmin[0], bmin[1], bmax[2]],
                [bmin[0], bmax[1], bmin[2]],
                [bmin[0], bmax[1], bmax[2]],
                [bmax[0], bmin[1], bmin[2]],
                [bmax[0], bmin[1], bmax[2]],
                [bmax[0], bmax[1], bmin[2]],
                [bmax[0], bmax[1], bmax[2]],
            ],
            dtype=np.float32,
        )
        corner_dists = np.linalg.norm(corners - center[None, :], axis=1)
        max_corner_dist = float(np.max(corner_dists)) if corner_dists.size > 0 else 0.0
        ratio_bbox = max_corner_dist / float(2.0 * self.emitter_radius)
        allowed = float(self.max_distance_ratio)
        if ratio_bbox > allowed:
            raise RuntimeError(
                "[ImportanceSampling][MaxDistance] Scene bbox-corner distance exceeds trained support. "
                "ratio_bbox={:.6f}x, allowed={:.6f}x, max_corner_distance={:.6f}, emitter_radius={:.6f}. "
                "Suggested fixes: increase --max_distance, reduce scene scale/range, or move the luminaire.".format(
                    ratio_bbox,
                    allowed,
                    max_corner_dist,
                    float(self.emitter_radius),
                )
            )

    def _emit_depth_debug(self, depth_dr, active, si2, scene) -> None:
        """Print per-depth lane stats.  Called from the symbolic loop but
        *not* decorated with @dr.syntax, so regular Python if/int/print work."""
        if not self._debug_depth_stats:
            return
        c_act = dr.count(active)
        c_v = dr.count(active & si2.is_valid())
        # Use max of the per-lane depth counter as a representative iteration label.
        d_max = dr.max(depth_dr)
        if self._has_learned_emission():
            if any(p is not None for p in self._custom_shape_ptrs_list):
                lrn = active & si2.is_valid() & self._is_custom_shape_dr(si2.shape)
            else:
                em = si2.emitter(scene, active & si2.is_valid())
                lrn = active & si2.is_valid() & self._is_custom_emitter_dr(em)
            c_l = dr.count(lrn)
            c_s = dr.count(lrn & self._mask_points_on_emitter_support(si2.p, lrn))
            c_b = dr.count(lrn & self._mask_points_in_student_bbox(si2.p, lrn))
            dr.eval(c_act, c_v, c_l, c_s, c_b, d_max)
            n_act = int(c_act[0])
            if n_act > 0:
                print(
                    f"  [depth={int(d_max[0])}] active={n_act}, si2_valid={int(c_v[0])}, "
                    f"learned_hit={int(c_l[0])}, in_support={int(c_s[0])}, in_bbox={int(c_b[0])}"
                )
        else:
            dr.eval(c_act, c_v, d_max)
            n_act = int(c_act[0])
            if n_act > 0:
                print(f"  [depth={int(d_max[0])}] active={n_act}, si2_valid={int(c_v[0])}")

    # ----- Multi-instance helpers --------------------------------------------------
    def _is_custom_shape_dr(self, shape_ptr) -> mi.Bool:
        """Mask of width W: True where shape_ptr matches any custom-luminaire instance."""
        if not self._custom_shape_ptrs_list:
            return mi.Bool(False)
        result = (shape_ptr == self._custom_shape_ptrs_list[0])
        for sp in self._custom_shape_ptrs_list[1:]:
            result = result | (shape_ptr == sp)
        return result

    def _is_custom_emitter_dr(self, emitter_ptr) -> mi.Bool:
        """Mask of width W: True where emitter_ptr matches any custom-luminaire instance."""
        if not self._custom_emitter_ptrs_list:
            return mi.Bool(False)
        result = (emitter_ptr == self._custom_emitter_ptrs_list[0])
        for ep in self._custom_emitter_ptrs_list[1:]:
            result = result | (emitter_ptr == ep)
        return result

    def _resolve_instance_idx_from_shape(self, shape_ptr) -> mi.UInt32:
        """Width-W instance index in [0, N); sentinel value N for non-custom shapes."""
        if self._n_custom <= 1:
            return mi.UInt32(0)
        instance_idx = mi.UInt32(self._n_custom)
        for k, sp in enumerate(self._custom_shape_ptrs_list):
            instance_idx = dr.select(shape_ptr == sp, mi.UInt32(k), instance_idx)
        return instance_idx

    def _resolve_instance_idx_from_emitter(self, emitter_ptr) -> mi.UInt32:
        """Width-W instance index in [0, N); sentinel value N for non-custom emitters."""
        if self._n_custom <= 1:
            return mi.UInt32(0)
        instance_idx = mi.UInt32(self._n_custom)
        for k, ep in enumerate(self._custom_emitter_ptrs_list):
            instance_idx = dr.select(emitter_ptr == ep, mi.UInt32(k), instance_idx)
        return instance_idx

    def _gather_per_row_geo_dr(self, instance_idx):
        """Return (center, bbox_min, bbox_span, emitter_radius) gathered per row.
        For N=1 returns None — callers fast-path on the singleton self.center_vec/etc.
        """
        if self._n_custom <= 1:
            return None
        safe_idx = dr.minimum(instance_idx, mi.UInt32(self._n_custom - 1))
        center = dr.gather(mi.Point3f, self._instance_centers_dr, safe_idx)
        bbox_min = dr.gather(mi.Point3f, self._instance_bbox_mins_dr, safe_idx)
        bbox_span = dr.gather(mi.Vector3f, self._instance_bbox_spans_dr, safe_idx)
        radius = dr.gather(mi.Float, self._instance_emitter_radii_dr, safe_idx)
        return center, bbox_min, bbox_span, radius

    def _gather_per_row_geo_torch(self, instance_idx_t: torch.Tensor):
        """Return (center, bbox_min, bbox_span) torch tensors gathered per row, each (B, 3).
        For N=1 returns None — callers fast-path on the cached (1, 3) tensors.
        """
        if self._n_custom <= 1:
            return None
        safe_idx = instance_idx_t.clamp(max=self._n_custom - 1).long()
        return (
            self._instance_centers_t[safe_idx],
            self._instance_bbox_mins_t[safe_idx],
            self._instance_bbox_spans_t[safe_idx],
        )

    def _gather_center_torch(self, instance_idx_t: torch.Tensor | None, *, n: int, dtype: torch.dtype) -> torch.Tensor:
        if instance_idx_t is not None:
            geo = self._gather_per_row_geo_torch(instance_idx_t)
            if geo is not None:
                return geo[0].to(device=self.device, dtype=dtype)
        return self._prepare_uniform_center_torch(self.center, n=n, dtype=dtype)

    def _gather_radius_torch(self, instance_idx_t: torch.Tensor | None, *, n: int, dtype: torch.dtype) -> torch.Tensor:
        if instance_idx_t is not None and self._n_custom > 1:
            safe_idx = instance_idx_t.clamp(min=0, max=self._n_custom - 1).long()
            return self._instance_emitter_radii_t[safe_idx].to(device=self.device, dtype=dtype)
        return torch.full((n,), float(self.emitter_radius), device=self.device, dtype=dtype)

    def _gather_max_distance_torch(self, instance_idx_t: torch.Tensor | None, *, n: int, dtype: torch.dtype) -> torch.Tensor:
        radius_t = self._gather_radius_torch(instance_idx_t, n=n, dtype=dtype)
        return radius_t * float(2.0 * self.max_distance_ratio)

    # ----- end multi-instance helpers ----------------------------------------------

    def _refresh_scene_cache_if_needed(self, scene: mi.Scene) -> None:
        scene_token = int(id(scene))
        if getattr(self, "_scene_cache_token", None) == scene_token:
            return

        self._single_custom_emitter = False
        self._scene_shapes = list(scene.shapes())
        self._custom_emitter_ptrs_list = [find_emitter_by_id(scene, eid) for eid in self.emitter_ids]
        self._custom_shape_ptrs_list = [None] * self._n_custom
        id_to_idx = {str(eid): i for i, eid in enumerate(self.emitter_ids)}
        for shape in self._scene_shapes:
            shape_emitter = shape.emitter()
            if shape_emitter is None:
                continue
            sid = str(shape_emitter.id()) if hasattr(shape_emitter, "id") else None
            if sid in id_to_idx:
                self._custom_shape_ptrs_list[id_to_idx[sid]] = shape
        # Backward-compat scalar aliases (first instance).
        self._custom_emitter_ptr = self._custom_emitter_ptrs_list[0]
        self._custom_shape_ptr = self._custom_shape_ptrs_list[0]
        emitters = scene.emitters()
        if len(emitters) == 1 and self._n_custom == 1:
            self._single_custom_emitter = str(emitters[0].id()) == str(self.emitter_id)

        if self.teacher_evaluator.is_enabled():
            self.teacher_evaluator.on_scene_changed(self._scene_shapes)

        self._validate_importance_sampling_scene_bounds(scene)
        self._scene_cache_token = scene_token

    def _sample_first_hit_ray(self, ray_ref: mi.Ray3f) -> mi.Ray3f:
        n = self.first_hit_anchor_normal
        world_dir = ray_ref.d / dr.maximum(dr.norm(ray_ref.d), 1e-6)
        origin = self.first_hit_anchor_point + n * self.first_hit_ray_epsilon
        return mi.Ray3f(origin, world_dir, ray_ref.time, ray_ref.wavelengths)

    @dr.syntax
    def sample(
        self: mi.SamplingIntegrator,
        scene: mi.Scene,
        sampler: mi.Sampler,
        ray: mi.RayDifferential3f,
        medium: mi.Medium = None,
        active: bool = True,
    ) -> tuple[mi.Color3f, mi.Bool]:
        L = mi.Spectrum(0.0)
        f = mi.Spectrum(1.0)
        eta = mi.Float(1.0)
        depth = mi.UInt32(1)
        ray = mi.Ray3f(ray)
        if self.first_hit_mode:
            ray = self._sample_first_hit_ray(ray)
        use_teacher_aovs = self._should_output_teacher_components()
        L_px = mi.Spectrum(0.0)
        L_pw = mi.Spectrum(0.0)
        L_pwk = mi.Spectrum(0.0)
        L_invcos = mi.Spectrum(0.0)

        self._refresh_scene_cache_if_needed(scene)
        if self.teacher_evaluator.is_enabled():
            self.teacher_evaluator.ensure_scene_setup(scene)

        bsdf_ctx = mi.BSDFContext()
        active = mi.Bool(active)

        si: mi.SurfaceInteraction3f = self._timed_ray_intersect(scene, ray, active)
        primary_active = active
        primary_emitter = si.emitter(scene, primary_active)
        primary_active = self._mask_has_emitter_ptr(primary_emitter, primary_active)
        primary_rad, primary_components = self._emitter_eval_with_components(
            primary_emitter,
            si,
            primary_active,
            remap_geometry_cull_to_shell=True,
        )
        L += primary_rad
        if use_teacher_aovs and primary_components is not None:
            L_px += primary_components[0]
            L_pw += primary_components[1]
            L_pwk += primary_components[2]
            L_invcos += primary_components[3]

        if self.max_depth >= 0:
            active &= depth < self.max_depth

        while active:
            ray_in = ray
            bsdf = si.bsdf(ray_in)

            active_em = active & mi.has_flag(bsdf.flags(), mi.BSDFFlags.Smooth)
            ds, em_weight, em_weight_components = self._timed_sample_emitter_manually(
                scene,
                si,
                sampler,
                True,
                active_em,
                ray_in,
                bsdf_ctx,
            )

            active_em &= ds.pdf != 0.0

            # For lanes without a valid NEE sample (ds.pdf==0), avoid feeding
            # potentially stale ds.d values into eval_pdf_sample().
            wo = si.to_local(dr.select(active_em, ds.d, mi.Vector3f(0.0)))

            bsdf_val, bsdf_pdf, bsdf_sample, bsdf_weight = self._timed_bsdf_eval_pdf_sample(
                bsdf,
                bsdf_ctx, si, wo, sampler.next_1d(), sampler.next_2d(), active
            )

            if dr.hint(self.debug_mode == "nee-only", mode="scalar"):
                mis_em = mi.Float(1.0)
            else:
                mis_em = dr.select(ds.delta, 1, mis_weight(ds.pdf, bsdf_pdf))
            nee_contrib = f * bsdf_val * em_weight * mis_em
            if self.nee_contribution_clamp > 0.0:
                nee_contrib = dr.minimum(
                    nee_contrib,
                    mi.Color3f(float(self.nee_contribution_clamp)),
                )
            L[active_em] += nee_contrib
            if use_teacher_aovs and em_weight_components is not None:
                nee_px = f * bsdf_val * em_weight_components[0] * mis_em
                nee_pw = f * bsdf_val * em_weight_components[1] * mis_em
                nee_pwk = f * bsdf_val * em_weight_components[2] * mis_em
                nee_invcos = f * bsdf_val * em_weight_components[3] * mis_em
                if self.nee_contribution_clamp > 0.0:
                    clamp_rgb = mi.Color3f(float(self.nee_contribution_clamp))
                    nee_px = dr.minimum(nee_px, clamp_rgb)
                    nee_pw = dr.minimum(nee_pw, clamp_rgb)
                    nee_pwk = dr.minimum(nee_pwk, clamp_rgb)
                    nee_invcos = dr.minimum(nee_invcos, clamp_rgb)
                L_px[active_em] += nee_px
                L_pw[active_em] += nee_pw
                L_pwk[active_em] += nee_pwk
                L_invcos[active_em] += nee_invcos

            if dr.hint(self.debug_mode == "nee-only", mode="scalar"):
                active = mi.Bool(False)
            else:
                f *= bsdf_weight
                eta *= bsdf_sample.eta

                fmax = dr.max(f)

                rr_prob = dr.minimum(fmax * dr.square(eta), 0.95)
                rr_active = depth >= self.rr_depth
                rr_continue = sampler.next_1d() < rr_prob

                f[rr_active] *= dr.rcp(dr.detach(rr_prob))

                active &= fmax != 0.0
                active &= ~rr_active | rr_continue

                ray = self._maybe_skip_past_emitter_support(
                    scene,
                    si,
                    bsdf_sample,
                    si.to_world(bsdf_sample.wo),
                    active,
                )
                si2: mi.SurfaceInteraction3f = self._timed_ray_intersect(scene, ray, active)

                # Per-depth diagnostic (enable with LUMINAIRE_DEBUG_DEPTH=1 env var).
                # Delegated to a plain method so @dr.syntax doesn't transform its if/print.
                self._emit_depth_debug(depth, active, si2, scene)

                bsdf_delta: mi.Bool = mi.has_flag(
                    bsdf_sample.sampled_type, mi.BSDFFlags.Delta
                )

                ds = mi.DirectionSample3f(scene, si=si2, ref=si)
                # Restrict MIS emitter-pdf evaluation to live lanes only.
                # Without this, inactive symbolic lanes may carry stale data into
                # custom IS pdf queries (pdf_dirs), producing spurious out-of-support stats.
                biased_one_mc_channel_idx_t = None
                if dr.hint(self._uses_one_mc_channel_biased_rgb_discrete_estimator(), mode="scalar"):
                    biased_one_mc_channel_idx_t = self._sample_one_mc_channel_indices(
                        dr.width(active),
                        dtype=torch.float32,
                    )
                emitter_pdf_active = active & (~bsdf_delta) & (bsdf_sample.pdf > 0.0)
                em_pdf = self._timed_pdf_emitter_direction_manually(
                    scene,
                    si,
                    ds,
                    emitter_pdf_active,
                    ray_in,
                    bsdf_ctx,
                    biased_one_mc_channel_idx_t,
                )

                mis_bsdf = mis_weight(bsdf_sample.pdf, em_pdf)

                emitter_active = active & (bsdf_sample.pdf > 0.0)
                emitter_ptr = si2.emitter(scene, emitter_active)
                emitter_active = self._mask_has_emitter_ptr(emitter_ptr, emitter_active)
                if dr.hint(self._uses_biased_bsdf_hit_estimator(), mode="scalar"):
                    emitter_rad, emitter_components = self._timed_eval_bsdf_hit_emitter_with_biased_override(
                        emitter_ptr,
                        si,
                        si2,
                        ds,
                        emitter_active,
                        ray_in,
                        bsdf_ctx,
                        biased_one_mc_channel_idx_t,
                    )
                else:
                    emitter_rad, emitter_components = self._timed_emitter_eval_with_components(
                        emitter_ptr,
                        si2,
                        emitter_active,
                        remap_geometry_cull_to_shell=self.geometry_cull,
                    )
                L[active] += f * emitter_rad * mis_bsdf
                if use_teacher_aovs and emitter_components is not None:
                    L_px[active] += f * emitter_components[0] * mis_bsdf
                    L_pw[active] += f * emitter_components[1] * mis_bsdf
                    L_pwk[active] += f * emitter_components[2] * mis_bsdf
                    L_invcos[active] += f * emitter_components[3] * mis_bsdf

                si = dr.detach(si2, True)

                depth[active] += 1

                if self.max_depth >= 0:
                    active &= depth < self.max_depth
                active &= si.is_valid()
                # Learned transparency is meant for direct emitter appearance
                # compositing, not for letting arbitrary secondary transport
                # continue through the luminaire into the scene behind it.
                active &= ~self._is_custom_transparency_hit(scene, si, ray, active)


        aovs = []
        if use_teacher_aovs:
            aovs = [
                L_px.x, L_px.y, L_px.z,
                L_pw.x, L_pw.y, L_pw.z,
                L_pwk.x, L_pwk.y, L_pwk.z,
                L_invcos.x, L_invcos.y, L_invcos.z,
            ]
        return L, (depth != 0), aovs
