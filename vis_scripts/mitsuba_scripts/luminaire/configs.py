from __future__ import annotations

import json
from dataclasses import dataclass

import mitsuba as mi


Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class CoreIntegratorConfig:
    max_depth: int
    rr_depth: int
    emitter_id: str
    radiance_scale: float
    radius_compensation: float
    max_batch: int
    is_max_batch: int | None
    collect_query_stats: bool
    importance_sampling_mode: str
    importance_sampling_ckpt_path: str
    importance_sampling_ckpt_state: str
    importance_sampling_rgb_estimator: str
    biased_grid_lookup_mode: str
    biased_bsdf_eval_mode: str
    nee_contribution_clamp: float
    emitter_radius: float
    max_distance_ratio: float
    center: Vec3
    bbox_min: Vec3
    bbox_span: Vec3
    bbox_was_provided: bool
    n_instances: int
    emitter_ids: tuple[str, ...]
    instance_centers: tuple[Vec3, ...]
    instance_bbox_mins: tuple[Vec3, ...]
    instance_bbox_spans: tuple[Vec3, ...]
    instance_emitter_radii: tuple[float, ...]
    instance_radius_compensations: tuple[float, ...]


@dataclass(frozen=True)
class StudentOverrideConfig:
    arch: str
    tcnn_input_mode: str
    tcnn_input_dim: int | None
    encoding: str | None
    n_levels: int | None
    n_features: int | None
    pos_octaves: int | None
    dir_octaves: int | None
    hidden_dim: int | None
    n_layers: int | None
    normal_conditioning_mode: str | None


@dataclass(frozen=True)
class StudentBootstrapConfig:
    distilled_ckpt_path: str
    tcnn_config_path: str | None
    drjit_config_path: str | None
    coords_dir: str
    dir_space: str
    dir_frame_mode: str
    overrides: StudentOverrideConfig


@dataclass(frozen=True)
class StudentRuntimeConfig:
    enabled: bool
    coords_dir: str
    dir_space: str
    dir_frame_mode: str
    arch: str
    normal_conditioning_mode: str
    tcnn_input_mode: str
    tcnn_input_dim: int | None
    encoding: str | None
    meta_dir_space: str | None
    dir_space_mismatch_with_meta: bool
    meta_dir_frame_mode: str | None
    dir_frame_mode_mismatch_with_meta: bool


@dataclass(frozen=True)
class TeacherIntegratorConfig:
    nf_experiment_dir: str
    photon_experiment_dir: str
    binning_experiment_dir: str
    eval_tile_size: int
    output_components: bool
    component_output_mode: str


@dataclass(frozen=True)
class IntegratorInitConfig:
    core: CoreIntegratorConfig
    student: StudentBootstrapConfig
    teacher: TeacherIntegratorConfig


def _parse_optional_int(value) -> int | None:
    if value is None:
        return None
    return int(value)


def _parse_optional_str(value) -> str | None:
    if value is None:
        return None
    txt = str(value)
    return txt if txt != "" else None


def _parse_vec3(value, *, default: tuple[float, float, float], name: str) -> tuple[float, float, float]:
    if value is None:
        return default
    if hasattr(value, "x"):
        return (float(value.x), float(value.y), float(value.z))
    try:
        vals = tuple(float(v) for v in value)
    except TypeError as exc:
        raise ValueError(f"Expected {name} to be a 3D vector.") from exc
    if len(vals) != 3:
        raise ValueError(f"Expected {name} to have 3 values, got {len(vals)}.")
    return vals


def _normalize_auto_token(value: str | None, *, default: str) -> str:
    txt = (value or "").strip().lower()
    if txt in {"", "none"}:
        return default
    return txt


def _is_auto_like(value: str | None) -> bool:
    return (value or "").strip().lower() in {"", "auto", "none"}


def _parse_bool_like(value) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    txt = str(value).strip().lower()
    if txt in {"1", "true", "yes", "y", "on"}:
        return True
    if txt in {"0", "false", "no", "n", "off"}:
        return False
    return None


def _validate_dir_space(value: str) -> str:
    out = str(value).lower()
    if out not in {"world", "local"}:
        raise ValueError(f"Unsupported dir_space '{value}'. Expected 'world' or 'local'.")
    return out


def _normalize_dir_frame_mode(value: str | None, *, default: str = "mesh_normal") -> str:
    out = (value or "").strip().lower()
    if out in {"", "auto", "none"}:
        out = default
    if out in {"mesh", "mesh_normal", "surface_normal"}:
        return "mesh_normal"
    if out in {"shell", "sphere_shell"}:
        return "shell"
    raise ValueError(
        f"Unsupported dir_frame_mode '{value}'. "
        "Expected one of {'mesh_normal', 'shell', 'auto'}."
    )


def _normalize_importance_sampling_mode(value) -> str:
    out = str(value or "auto").strip().lower()
    if out in {"", "default"}:
        out = "auto"
    if out not in {"auto", "learned", "uniform_area", "uniform_hem", "uniform_sphcap"}:
        raise ValueError(
            f"Unsupported importance_sampling_mode '{value}'. "
            "Expected one of {'auto', 'learned', 'uniform_area', 'uniform_hem', 'uniform_sphcap'}."
        )
    return out


def _normalize_importance_sampling_rgb_estimator(value) -> str:
    out = str(value or "unbiased").strip().lower()
    if out in {"", "default", "auto"}:
        out = "unbiased"
    if out == "biased_onemcch":
        out = "biased_oneMCch"
    if out == "biased_onemcch_lum":
        out = "biased_oneMCch_lum"
    if out not in {
        "unbiased",
        "biased",
        "biased_bsdf_weighted",
        "biased_luminance",
        "biased_luminance_cosweighted",
        "biased_oneMCch",
        "biased_oneMCch_lum",
    }:
        raise ValueError(
            f"Unsupported importance_sampling_rgb_estimator '{value}'. "
            "Expected one of {'unbiased', 'biased', 'biased_bsdf_weighted', "
            "'biased_luminance', 'biased_luminance_cosweighted', "
            "'biased_oneMCch', 'biased_oneMCch_lum'}."
        )
    return out


def _normalize_importance_sampling_ckpt_state(value) -> str:
    out = str(value or "auto").strip().lower()
    if out in {"", "default"}:
        out = "auto"
    if out not in {"auto", "model", "raw", "ema"}:
        raise ValueError(
            f"Unsupported importance_sampling_ckpt_state '{value}'. "
            "Expected one of {'auto', 'model', 'raw', 'ema'}."
        )
    return out


def _normalize_biased_grid_lookup_mode(value) -> str:
    out = str(value or "piecewise").strip().lower()
    if out in {"", "default", "auto"}:
        out = "piecewise"
    if out not in {"piecewise", "bilinear"}:
        raise ValueError(
            f"Unsupported biased_grid_lookup_mode '{value}'. "
            "Expected one of {'piecewise', 'bilinear'}."
        )
    return out


def _normalize_biased_bsdf_eval_mode(value) -> str:
    out = str(value or "distilled").strip().lower()
    if out in {"", "default", "auto"}:
        out = "distilled"
    if out not in {"biased", "distilled"}:
        raise ValueError(
            f"Unsupported biased_bsdf_eval_mode '{value}'. "
            "Expected one of {'biased', 'distilled'}."
        )
    return out


def parse_integrator_init_config(props: mi.Properties) -> IntegratorInitConfig:
    max_batch = int(props.get("max_batch", 2**18))
    is_max_batch = _parse_optional_int(props.get("is_max_batch", None))
    collect_query_stats = bool(props.get("collect_query_stats", False))
    radiance_scale = float(props.get("radiance_scale", def_value=1.0))
    radius_compensation = float(props.get("radius_compensation", def_value=1.0))
    if not (radius_compensation == radius_compensation) or radius_compensation in {float("inf"), float("-inf")}:
        radius_compensation = 1.0
    emitter_radius = float(props.get("emitter_radius", def_value=1.0))
    if not (emitter_radius == emitter_radius) or emitter_radius <= 0.0 or emitter_radius in {float("inf"), float("-inf")}:
        emitter_radius = 1.0
    max_distance_ratio = float(props.get("max_distance_ratio", def_value=10.0))
    if (
        not (max_distance_ratio == max_distance_ratio)
        or max_distance_ratio <= 0.0
        or max_distance_ratio in {float("inf"), float("-inf")}
    ):
        max_distance_ratio = 10.0
    nee_contribution_clamp = float(props.get("nee_contribution_clamp", def_value=0.0))
    if (
        not (nee_contribution_clamp == nee_contribution_clamp)
        or nee_contribution_clamp in {float("inf"), float("-inf")}
    ):
        nee_contribution_clamp = 0.0

    tcnn_cfg = _parse_optional_str(props.get("tcnn_config_path", None))
    if tcnn_cfg is not None and tcnn_cfg.strip().lower() in {"", "none", "auto"}:
        tcnn_cfg = None
    drjit_cfg = _parse_optional_str(props.get("drjit_config_path", None))
    if drjit_cfg is not None and drjit_cfg.strip().lower() in {"", "none", "auto"}:
        drjit_cfg = None

    student_arch = _normalize_auto_token(props.get("student_arch", "auto"), default="auto")
    student_mode = _normalize_auto_token(props.get("tcnn_input_mode", "auto"), default="auto")

    normal_cond_override = _parse_optional_str(props.get("normal_conditioning_mode", None))
    if normal_cond_override is not None:
        normal_cond_override = normal_cond_override.lower()

    overrides = StudentOverrideConfig(
        arch=student_arch,
        tcnn_input_mode=student_mode,
        tcnn_input_dim=_parse_optional_int(props.get("tcnn_input_dim", None)),
        encoding=_parse_optional_str(props.get("encoding", None)),
        n_levels=_parse_optional_int(props.get("n_levels", None)),
        n_features=_parse_optional_int(props.get("n_features", None)),
        pos_octaves=_parse_optional_int(props.get("pos_octaves", None)),
        dir_octaves=_parse_optional_int(props.get("dir_octaves", None)),
        hidden_dim=_parse_optional_int(props.get("hidden_dim", None)),
        n_layers=_parse_optional_int(props.get("n_layers", None)),
        normal_conditioning_mode=normal_cond_override,
    )

    teacher_component_output_mode = str(props.get("teacher_component_output_mode", "radiance")).lower()
    if teacher_component_output_mode not in {"radiance", "px", "pw", "pwk", "invcos"}:
        raise ValueError(
            "Unsupported teacher_component_output_mode "
            f"'{teacher_component_output_mode}'. Expected one of: radiance, px, pw, pwk, invcos."
        )

    bbox_min_raw = props.get("bbox_min", None)
    bbox_span_raw = props.get("bbox_span", None)
    bbox_was_provided = bbox_min_raw is not None and bbox_span_raw is not None

    single_emitter_id = str(props.get("emitter_id", def_value="custom_emitter"))
    single_center = _parse_vec3(props.get("center", None), default=(0.0, 0.0, 0.0), name="center")
    single_bbox_min = _parse_vec3(bbox_min_raw, default=(0.0, 0.0, 0.0), name="bbox_min")
    single_bbox_span = _parse_vec3(bbox_span_raw, default=(1.0, 1.0, 1.0), name="bbox_span")

    instance_ids_raw = _parse_optional_str(props.get("instance_emitter_ids", None))
    instance_centers_raw = _parse_optional_str(props.get("instance_centers", None))
    instance_bbox_mins_raw = _parse_optional_str(props.get("instance_bbox_mins", None))
    instance_bbox_spans_raw = _parse_optional_str(props.get("instance_bbox_spans", None))
    instance_radii_raw = _parse_optional_str(props.get("instance_emitter_radii", None))
    instance_radcomp_raw = _parse_optional_str(props.get("instance_radius_compensations", None))

    if instance_ids_raw is not None:
        emitter_ids_list = tuple(str(s) for s in json.loads(instance_ids_raw))
        centers_list = tuple(_parse_vec3(v, default=single_center, name=f"instance_centers[{i}]")
                             for i, v in enumerate(json.loads(instance_centers_raw or "[]")))
        bbox_mins_list = tuple(_parse_vec3(v, default=single_bbox_min, name=f"instance_bbox_mins[{i}]")
                               for i, v in enumerate(json.loads(instance_bbox_mins_raw or "[]")))
        bbox_spans_list = tuple(_parse_vec3(v, default=single_bbox_span, name=f"instance_bbox_spans[{i}]")
                                for i, v in enumerate(json.loads(instance_bbox_spans_raw or "[]")))
        radii_list = tuple(float(v) for v in json.loads(instance_radii_raw or "[]"))
        radcomp_list = tuple(float(v) for v in json.loads(instance_radcomp_raw or "[]"))
        n_instances = len(emitter_ids_list)
        if not (len(centers_list) == len(bbox_mins_list) == len(bbox_spans_list) == n_instances):
            raise ValueError(
                f"Per-instance arrays length mismatch: emitter_ids={n_instances}, "
                f"centers={len(centers_list)}, bbox_mins={len(bbox_mins_list)}, "
                f"bbox_spans={len(bbox_spans_list)}"
            )
        if len(radii_list) != n_instances:
            radii_list = tuple([emitter_radius] * n_instances)
        if len(radcomp_list) != n_instances:
            radcomp_list = tuple([radius_compensation] * n_instances)
    else:
        n_instances = 1
        emitter_ids_list = (single_emitter_id,)
        centers_list = (single_center,)
        bbox_mins_list = (single_bbox_min,)
        bbox_spans_list = (single_bbox_span,)
        radii_list = (emitter_radius,)
        radcomp_list = (radius_compensation,)

    return IntegratorInitConfig(
        core=CoreIntegratorConfig(
            max_depth=int(props.get("max_depth", def_value=16)),
            rr_depth=int(props.get("rr_depth", def_value=4)),
            emitter_id=emitter_ids_list[0],
            radiance_scale=radiance_scale,
            radius_compensation=radius_compensation,
            max_batch=max_batch,
            is_max_batch=is_max_batch,
            collect_query_stats=collect_query_stats,
            importance_sampling_mode=_normalize_importance_sampling_mode(
                props.get("importance_sampling_mode", "auto")
            ),
            importance_sampling_ckpt_path=str(props.get("importance_sampling_ckpt_path", "") or ""),
            importance_sampling_ckpt_state=_normalize_importance_sampling_ckpt_state(
                props.get("importance_sampling_ckpt_state", "auto")
            ),
            importance_sampling_rgb_estimator=_normalize_importance_sampling_rgb_estimator(
                props.get("importance_sampling_rgb_estimator", "unbiased")
            ),
            biased_grid_lookup_mode=_normalize_biased_grid_lookup_mode(
                props.get("biased_grid_lookup_mode", "piecewise")
            ),
            biased_bsdf_eval_mode=_normalize_biased_bsdf_eval_mode(
                props.get("biased_bsdf_eval_mode", "distilled")
            ),
            nee_contribution_clamp=nee_contribution_clamp,
            emitter_radius=emitter_radius,
            max_distance_ratio=max_distance_ratio,
            center=centers_list[0],
            bbox_min=bbox_mins_list[0],
            bbox_span=bbox_spans_list[0],
            bbox_was_provided=bbox_was_provided,
            n_instances=n_instances,
            emitter_ids=emitter_ids_list,
            instance_centers=centers_list,
            instance_bbox_mins=bbox_mins_list,
            instance_bbox_spans=bbox_spans_list,
            instance_emitter_radii=radii_list,
            instance_radius_compensations=radcomp_list,
        ),
        student=StudentBootstrapConfig(
            distilled_ckpt_path=str(props.get("distilled_ckpt_path", "") or ""),
            tcnn_config_path=tcnn_cfg,
            drjit_config_path=drjit_cfg,
            coords_dir=str(props.get("coords_dir", "auto")).lower(),
            dir_space=str(props.get("dir_space", "auto")).lower(),
            dir_frame_mode=str(props.get("dir_frame_mode", "auto")).lower(),
            overrides=overrides,
        ),
        teacher=TeacherIntegratorConfig(
            nf_experiment_dir=str(props.get("teacher_nf_experiment_dir", "") or ""),
            photon_experiment_dir=str(props.get("teacher_photon_experiment_dir", "") or ""),
            binning_experiment_dir=str(props.get("teacher_binning_experiment_dir", "") or ""),
            eval_tile_size=int(props.get("teacher_eval_tile_size", max_batch)),
            output_components=bool(props.get("output_teacher_components", False)),
            component_output_mode=teacher_component_output_mode,
        ),
    )


def resolve_student_runtime_without_checkpoint(bootstrap: StudentBootstrapConfig) -> StudentRuntimeConfig:
    coords_dir = "spherical" if _is_auto_like(bootstrap.coords_dir) else str(bootstrap.coords_dir).lower()
    # Match train_NF_simple_lumpos default (dir_world_space=False -> local).
    dir_space = "local" if _is_auto_like(bootstrap.dir_space) else str(bootstrap.dir_space).lower()
    dir_space = _validate_dir_space(dir_space)
    dir_frame_mode = _normalize_dir_frame_mode(bootstrap.dir_frame_mode, default="mesh_normal")
    return StudentRuntimeConfig(
        enabled=False,
        coords_dir=coords_dir,
        dir_space=dir_space,
        dir_frame_mode=dir_frame_mode,
        arch="tcnn",
        normal_conditioning_mode="use",
        tcnn_input_mode="uv2",
        tcnn_input_dim=None,
        encoding=None,
        meta_dir_space=None,
        dir_space_mismatch_with_meta=False,
        meta_dir_frame_mode=None,
        dir_frame_mode_mismatch_with_meta=False,
    )


def resolve_student_runtime_from_checkpoint(
    bootstrap: StudentBootstrapConfig,
    *,
    meta: dict,
    student_info: dict,
) -> StudentRuntimeConfig:
    student_arch = str(student_info.get("student_arch", "tcnn"))
    is_ncl_appearance = student_arch in {"ncl_appearance", "paper_mlp"}
    coords_dir = str(bootstrap.coords_dir).lower()
    if _is_auto_like(coords_dir):
        coords_dir = str(meta.get("coords_dir") or "").lower()
    if not coords_dir:
        coords_dir = "ncl_shell" if is_ncl_appearance else "spherical"

    meta_dir_space = meta.get("dir_space")
    if meta_dir_space is None:
        # Backward compatibility with metadata that stores only dir_world_space.
        legacy_world = _parse_bool_like(meta.get("dir_world_space"))
        if legacy_world is not None:
            meta_dir_space = "world" if legacy_world else "local"
    dir_space = str(bootstrap.dir_space).lower()
    if _is_auto_like(dir_space):
        # Match train_NF_simple_lumpos default (dir_world_space=False -> local).
        if meta_dir_space:
            dir_space = str(meta_dir_space).lower()
        else:
            dir_space = "world" if is_ncl_appearance else "local"
    dir_space = _validate_dir_space(dir_space)

    meta_dir_frame_mode = meta.get("dir_frame_mode", meta.get("direction_frame_mode"))
    dir_frame_mode = str(bootstrap.dir_frame_mode).lower()
    if _is_auto_like(dir_frame_mode):
        if meta_dir_frame_mode:
            dir_frame_mode = str(meta_dir_frame_mode).lower()
        else:
            dir_frame_mode = "shell" if is_ncl_appearance else "mesh_normal"
    dir_frame_mode = _normalize_dir_frame_mode(dir_frame_mode, default="mesh_normal")

    mismatch = bool(meta_dir_space) and (str(meta_dir_space).lower() != dir_space)
    frame_mismatch = False
    if meta_dir_frame_mode is not None:
        meta_mode_norm = _normalize_dir_frame_mode(str(meta_dir_frame_mode), default="mesh_normal")
        frame_mismatch = meta_mode_norm != dir_frame_mode
    return StudentRuntimeConfig(
        enabled=True,
        coords_dir=coords_dir,
        dir_space=dir_space,
        dir_frame_mode=dir_frame_mode,
        arch=student_arch,
        normal_conditioning_mode=str(student_info.get("normal_conditioning_mode", "use")).lower(),
        tcnn_input_mode=str(student_info.get("tcnn_input_mode", "uv2")).lower(),
        tcnn_input_dim=student_info.get("tcnn_input_dim", None),
        encoding=student_info.get("encoding", None),
        meta_dir_space=str(meta_dir_space) if meta_dir_space is not None else None,
        dir_space_mismatch_with_meta=mismatch,
        meta_dir_frame_mode=str(meta_dir_frame_mode) if meta_dir_frame_mode is not None else None,
        dir_frame_mode_mismatch_with_meta=frame_mismatch,
    )
