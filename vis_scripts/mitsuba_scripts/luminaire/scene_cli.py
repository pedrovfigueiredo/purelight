from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from utils.utils import save_exr
from vis_scripts.mitsuba_scripts.render_utils import (
    compute_emitter_max_distance_ratio,
    fibonacci_sphere,
    max_distance_to_scene,
    render,
    xml_to_dict,
)
from vis_scripts.mitsuba_scripts.luminaire.gt_scene_common import (
    _copy_scene_tree as _shared_copy_scene_tree,
    _load_connector_scene_dict as _shared_load_connector_scene_dict,
    prepare_scene_dict_for_runtime_load as _shared_prepare_scene_dict_for_runtime_load,
)

from .model_io import SPHERE_RADIUS_SHELL_MULTIPLIER, _compute_emitter_world_sphere

mi.set_variant("cuda_ad_rgb")

_EMITTER_TYPES = {
    "area",
    "point",
    "constant",
    "envmap",
    "sun",
    "sky",
    "sunsky",
    "spot",
    "projector",
    "directional",
}


def _uses_sphere_shell_mode(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "sphere_shell_mode", False))


def _uses_geometry_cull(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "geometry_cull", False))


def _is_ncl_appearance_arch_name(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"ncl_appearance", "paper_mlp"}


def _resolve_uniform_sphere_shell_radius(scale: list[float] | tuple[float, ...] | np.ndarray) -> float:
    scale_vec = np.asarray(scale, dtype=np.float32).reshape(3)
    if not np.all(np.isfinite(scale_vec)):
        raise ValueError(f"--sphere_shell_mode requires finite scale values; got scale={scale_vec.tolist()}.")
    if not np.allclose(scale_vec, scale_vec[0], rtol=1e-6, atol=1e-6):
        raise ValueError(
            "--sphere_shell_mode requires uniform scale; got scale={}.".format(scale_vec.tolist())
        )
    radius = float(scale_vec[0])
    if radius <= 0.0:
        raise ValueError(
            "--sphere_shell_mode requires a strictly positive uniform scale; got scale={}.".format(
                scale_vec.tolist()
            )
        )
    return radius


def _compute_runtime_emitter_sphere(
    args: argparse.Namespace,
    *,
    emitter_translate: list[float],
    scale: list[float] | None = None,
) -> tuple[np.ndarray, float, float]:
    scale_use = list(scale) if scale is not None else list(args.scale)
    if _uses_sphere_shell_mode(args):
        center = np.asarray(emitter_translate, dtype=np.float32).reshape(3)
        radius = _resolve_uniform_sphere_shell_radius(scale_use)
        return center, radius, 1.0

    center, radius = _compute_emitter_world_sphere(
        args.emitter_path,
        normalize_mode=args.normalize_mode,
        scale=scale_use,
        translate=emitter_translate,
    )
    _, base_radius = _compute_emitter_world_sphere(
        args.emitter_path,
        normalize_mode=args.normalize_mode,
        scale=[1.0, 1.0, 1.0],
        translate=emitter_translate,
    )
    return np.asarray(center, dtype=np.float32).reshape(3), float(radius), float(base_radius)


def _read_checkpoint_student_arch(ckpt_path: str) -> str | None:
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if not isinstance(ckpt, dict):
        return None
    meta = ckpt.get("meta", {})
    if not isinstance(meta, dict):
        return None
    value = meta.get("student_arch", None)
    if value is None:
        return None
    return str(value).strip().lower() or None


def _resolve_integrator_selection(
    args: argparse.Namespace,
    *,
    integrator_type: str,
    integrator_profile: str,
) -> tuple[str, str]:
    if integrator_type != "auto" or integrator_profile != "auto":
        return str(integrator_type), str(integrator_profile)

    student_arch = str(getattr(args, "student_arch", "auto") or "auto").strip().lower()
    if student_arch == "drjit":
        return "mypath_drjit_mesh", "drjit_mesh"
    if student_arch in {"tcnn", "torch_distill", "ncl_appearance", "paper_mlp"}:
        return "mypath", "default"

    ckpt_student_arch = None
    if getattr(args, "distilled_ckpt_path", ""):
        ckpt_student_arch = _read_checkpoint_student_arch(args.distilled_ckpt_path)

    if ckpt_student_arch == "drjit":
        return "mypath_drjit_mesh", "drjit_mesh"
    return "mypath", "default"


def _sanitize_prefix(name: str) -> str:
    if not name:
        return "luminaire_"
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(name))
    if not safe.endswith("_"):
        safe += "_"
    return safe


def _update_ids_recursive(obj, id_map: dict) -> None:
    if isinstance(obj, dict):
        obj_id = obj.get("id")
        if obj_id in id_map:
            obj["id"] = id_map[obj_id]
        if obj.get("type") == "ref" and obj.get("id") in id_map:
            obj["id"] = id_map[obj["id"]]
        for value in obj.values():
            _update_ids_recursive(value, id_map)
    elif isinstance(obj, list):
        for item in obj:
            _update_ids_recursive(item, id_map)


def _prefix_scene_dict(scene_dict: dict, prefix: str, existing_keys: set) -> dict:
    id_map = {}
    remapped = {}
    for key, value in scene_dict.items():
        new_key = f"{prefix}{key}"
        base_key = new_key
        suffix = 1
        while new_key in existing_keys or new_key in remapped:
            new_key = f"{base_key}_{suffix}"
            suffix += 1
        id_map[key] = new_key
        remapped[new_key] = value
    for value in remapped.values():
        _update_ids_recursive(value, id_map)
    return remapped


def _find_sensor_keys(scene_dict: dict) -> list:
    sensor_types = {"perspective", "thinlens", "orthographic", "spherical", "telecentric"}
    keys = []
    for key, value in scene_dict.items():
        if not isinstance(value, dict):
            continue
        if key == "sensor":
            keys.append(key)
            continue
        if "film" in value and "sampler" in value:
            keys.append(key)
            continue
        if value.get("type") in sensor_types:
            keys.append(key)
    return keys


def _update_sensor_film(sensor_dict: dict, width, height) -> None:
    film = sensor_dict.get("film")
    if not isinstance(film, dict):
        return
    if width is not None:
        film["width"] = int(width)
    if height is not None:
        film["height"] = int(height)


def _normalize_vec3(vec: np.ndarray, *, default: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return np.asarray(default, dtype=np.float32)
    return arr / norm


def _extract_scene_camera_pose(scene_dict: dict, sensor_key: str) -> tuple[list[float], list[float], list[float]]:
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError(f"Sensor '{sensor_key}' is missing or invalid.")

    to_world = sensor.get("to_world")
    if to_world is None or not hasattr(to_world, "matrix"):
        origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return origin.tolist(), target.tolist(), up.tolist()

    mat = np.array(to_world.matrix, dtype=np.float32).reshape(4, 4)
    origin = mat[:3, 3]
    forward = _normalize_vec3(mat[:3, 2], default=[0.0, 0.0, 1.0])
    up = _normalize_vec3(mat[:3, 1], default=[0.0, 1.0, 0.0])
    target = origin + forward
    return origin.tolist(), target.tolist(), up.tolist()


def _strip_emitters_in_place(scene_dict: dict) -> int:
    removed = 0

    for key in list(scene_dict.keys()):
        value = scene_dict[key]
        if isinstance(value, dict) and str(value.get("type", "")).lower() in _EMITTER_TYPES:
            scene_dict.pop(key, None)
            removed += 1
            continue

        removed += _strip_nested_emitters_in_place(value)

    return removed


def _strip_nested_emitters_in_place(node) -> int:
    removed = 0
    if isinstance(node, dict):
        if isinstance(node.get("emitter"), dict):
            node.pop("emitter", None)
            removed += 1
        for value in node.values():
            removed += _strip_nested_emitters_in_place(value)
    elif isinstance(node, list):
        for item in node:
            removed += _strip_nested_emitters_in_place(item)
    return removed


def _default_sensor_scene_dict(width, height) -> dict:
    cbox = mi.cornell_box()
    sensor = cbox.get("sensor")
    if not isinstance(sensor, dict):
        raise ValueError("Failed to build default sensor for emitter-only render.")
    _update_sensor_film(sensor, width, height)
    return {"sensor": sensor}


def _camera_target(args, emitter_scene_dict: dict, scene_center: list[float] | None):
    if args.normalize_mode != "none":
        if scene_center is None:
            return [float(args.translate[0]), float(args.translate[1]), float(args.translate[2])]
        return [
            float(scene_center[0]) + float(args.translate[0]),
            float(scene_center[1]) + float(args.translate[1]),
            float(scene_center[2]) + float(args.translate[2]),
        ]
    dummy_scene = mi.load_dict(emitter_scene_dict)
    bbox = dummy_scene.bbox()
    t = bbox.center()
    return [float(t.x), float(t.y), float(t.z)]


def _load_scene_dict_and_center(args: argparse.Namespace) -> tuple[dict, list[float] | None, mi.Scene | None]:
    if args.emitter_only:
        if args.scene_path:
            if args.first_hit_render_xy is not None:
                print(
                    "Emitter-only render: --scene_path is used only for --first_hit_render_xy "
                    "intersection query."
                )
            else:
                print("Warning: --emitter_only ignores --scene_path; rendering only the emitter.")
        return _default_sensor_scene_dict(args.width, args.height), None, None

    if args.scene_path:
        scene_dict = xml_to_dict(args.scene_path, normalize_mode="none")
        if bool(getattr(args, "strip_scene_emitters", False)) and (not bool(getattr(args, "render_gt", False))):
            removed_emitters = _strip_emitters_in_place(scene_dict)
            if removed_emitters > 0:
                print(
                    "[Scene] Removed {} emitter node(s) from --scene_path to render with "
                    "the injected learned emitter only (--strip_scene_emitters).".format(
                        removed_emitters
                    )
                )
        scene_for_ratio = mi.load_dict(_shared_prepare_scene_dict_for_runtime_load(scene_dict))
    else:
        print("No --scene_path provided; using the Cornell box.")
        scene_dict = mi.cornell_box()
        if args.width is not None:
            scene_dict["sensor"]["film"]["width"] = int(args.width)
        if args.height is not None:
            scene_dict["sensor"]["film"]["height"] = int(args.height)
        for key in ("small-box", "large-box", "light"):
            if key in scene_dict:
                del scene_dict[key]

        # Add square rectangle diffuse blocker
        scene_dict["blocker"] = {
            "type": "cube",
            "to_world": 
            mi.ScalarAffineTransform4f.translate([0, -0.8, 0])
            @ mi.ScalarAffineTransform4f.scale([0.25, 0.01, 0.25])
            @ mi.ScalarAffineTransform4f.rotate([1, 0, 0], 270),
        }
        
        scene_for_ratio = mi.load_dict(_shared_prepare_scene_dict_for_runtime_load(scene_dict))

    scene_bbox = scene_for_ratio.bbox()
    scene_center = [
        float(scene_bbox.center().x),
        float(scene_bbox.center().y),
        float(scene_bbox.center().z),
    ]
    return scene_dict, scene_center, scene_for_ratio


def _load_scene_dict_for_first_hit_query(args: argparse.Namespace) -> dict:
    if args.scene_path:
        scene_dict = xml_to_dict(args.scene_path, normalize_mode="none")
        if bool(getattr(args, "strip_scene_emitters", False)) and (not bool(getattr(args, "render_gt", False))):
            _strip_emitters_in_place(scene_dict)
        return scene_dict

    print("No --scene_path provided; using the Cornell box for first-hit query.")
    scene_dict = mi.cornell_box()
    if args.width is not None:
        scene_dict["sensor"]["film"]["width"] = int(args.width)
    if args.height is not None:
        scene_dict["sensor"]["film"]["height"] = int(args.height)
    for key in ("small-box", "large-box", "light"):
        if key in scene_dict:
            del scene_dict[key]
    return scene_dict


def _compute_first_hit_anchor(
    args: argparse.Namespace,
    *,
    luminaire_center: list[float],
) -> dict:
    def _vec3_lane0_to_list(v) -> list[float]:
        arr = np.array(v)
        if arr.ndim == 1:
            if arr.shape[0] != 3:
                raise ValueError(f"Expected vec3 shape, got {arr.shape}.")
            return [float(arr[0]), float(arr[1]), float(arr[2])]
        arr = arr.reshape(3, -1)
        return [float(arr[0, 0]), float(arr[1, 0]), float(arr[2, 0])]

    query_scene_dict = _load_scene_dict_for_first_hit_query(args)
    query_args = copy.copy(args)
    if getattr(args, "first_hit_query_width", None) is not None:
        query_args.width = int(args.first_hit_query_width)
    if getattr(args, "first_hit_query_height", None) is not None:
        query_args.height = int(args.first_hit_query_height)
    _, width, height = _configure_sensor_scene(query_scene_dict, query_args)

    px = int(args.first_hit_render_xy[0])
    py_input = int(args.first_hit_render_xy[1])
    if px < 0 or px >= int(width) or py_input < 0 or py_input >= int(height):
        raise ValueError(
            f"--first_hit_render_xy ({px}, {py_input}) is outside film bounds [0, {int(width) - 1}] x [0, {int(height) - 1}]."
        )
    py = py_input

    scene = mi.load_dict(_shared_prepare_scene_dict_for_runtime_load(query_scene_dict))
    sensor = scene.sensors()[0]
    film_sample = mi.Point2f(
        (float(px) + 0.5) / float(width),
        (float(py) + 0.5) / float(height),
    )
    aperture_sample = mi.Point2f(0.5, 0.5)
    ray, _ = sensor.sample_ray(0.0, 0.5, film_sample, aperture_sample, True)
    si = scene.ray_intersect(mi.Ray3f(ray), True)
    if not bool(dr.all(si.is_valid())):
        raise ValueError(
            f"--first_hit_render_xy ({px}, {py_input}) did not hit scene geometry. "
            "Please choose a different pixel."
        )

    hit_point = _vec3_lane0_to_list(si.p)
    hit_normal = _vec3_lane0_to_list(si.n)
    target = [float(luminaire_center[0]), float(luminaire_center[1]), float(luminaire_center[2])]
    print(
        "[FirstHit] pixel_input=({}, {}), pixel_internal=({}, {}), point={}, normal={}, target={}".format(
            px,
            py_input,
            px,
            py,
            hit_point,
            hit_normal,
            target,
        )
    )
    return {
        "pixel_xy_input": [px, py_input],
        "pixel_xy_internal": [px, py],
        "film_size": [int(width), int(height)],
        "first_hit_point": hit_point,
        "first_hit_normal": hit_normal,
        "first_hit_target": target,
        "source_scene": str(args.scene_path) if args.scene_path else "cornell_box",
    }


def _configure_first_hit_render_sensor(
    scene_dict: dict,
    *,
    sensor_key: str,
    first_hit_config: dict | None,
) -> None:
    if first_hit_config is None:
        return
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError("Invalid sensor dictionary while configuring first-hit rendering.")
    hit_point = [float(v) for v in first_hit_config["first_hit_point"]]
    hit_normal = [float(v) for v in first_hit_config["first_hit_normal"]]
    target = [float(v) for v in first_hit_config["first_hit_target"]]
    sensor["to_world"] = mi.ScalarTransform4f.look_at(
        origin=hit_point,
        target=target,
        up=hit_normal,
    )
    print(
        "[FirstHit] configured sensor pose for first-hit rendering "
        f"(sensor='{sensor_key}', type='{sensor.get('type', 'unknown')}', target={target}, up={hit_normal})."
    )


def _parse_instances_arg(args: argparse.Namespace) -> list[dict]:
    """Parse --instances / --instances_path into a normalized list of {translate, scale} dicts.

    Falls back to a single-instance list built from --translate / --scale.
    Each output entry is guaranteed to have 3-element 'translate' and 'scale' lists of floats.
    """
    if getattr(args, "instances", None) and getattr(args, "instances_path", None):
        raise ValueError("Pass --instances OR --instances_path, not both.")
    raw = None
    if getattr(args, "instances", None):
        raw = args.instances
    elif getattr(args, "instances_path", None):
        with open(args.instances_path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    if raw is None:
        return [{
            "translate": [float(v) for v in args.translate],
            "scale": [float(v) for v in args.scale],
        }]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        # PowerShell users sometimes paste bash-escaped JSON inside single quotes,
        # which passes literal backslashes through (e.g. [{\"translate\": ... }]).
        normalized = raw.replace(r"\"", '"')
        if normalized != raw:
            try:
                parsed = json.loads(normalized)
            except json.JSONDecodeError:
                parsed = None
            else:
                raw = normalized
        else:
            parsed = None
        if parsed is None:
            raise ValueError(
                "Failed to parse --instances as JSON. If using PowerShell, wrap the whole "
                "value in single quotes and do not escape the inner double quotes, e.g. "
                "--instances '[{\"translate\":[0,1.5,0],\"scale\":[1,1,1]}]'."
            ) from exc
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise ValueError("--instances must be a non-empty JSON list.")
    out = []
    for i, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise ValueError(f"--instances[{i}] must be an object with 'translate' and 'scale'.")
        translate = entry.get("translate", [0.0, 0.0, 0.0])
        scale = entry.get("scale", [1.0, 1.0, 1.0])
        translate = [float(v) for v in translate]
        scale = [float(v) for v in scale]
        if len(translate) != 3 or len(scale) != 3:
            raise ValueError(
                f"--instances[{i}] translate/scale must each have 3 floats; got "
                f"translate={translate}, scale={scale}."
            )
        out.append({"translate": translate, "scale": scale})
    return out


def _resolve_emitter_translate(
    scene_center: list[float] | None,
    translate: list[float],
    *,
    translate_absolute: bool = False,
) -> list[float]:
    offset = [float(translate[0]), float(translate[1]), float(translate[2])]
    if scene_center is None or translate_absolute:
        return offset
    return [scene_center[0] + offset[0], scene_center[1] + offset[1], scene_center[2] + offset[2]]


def _load_emitter_scene_dict(
    args: argparse.Namespace,
    emitter_translate: list[float],
    *,
    scale: list[float] | None = None,
) -> dict:
    scale_use = list(scale) if scale is not None else list(args.scale)
    to_world_transform = (
        mi.ScalarAffineTransform4f.translate(emitter_translate)
        @ mi.ScalarAffineTransform4f.scale(scale_use)
    )
    if _uses_sphere_shell_mode(args) and not _uses_geometry_cull(args):
        _resolve_uniform_sphere_shell_radius(scale_use)
        return {
            "sphere_shell": {
                "type": "sphere",
                "to_world": to_world_transform,
                # Sphere-shell mode should use the sphere as the actual emitting
                # intersection surface. A null BSDF makes the shell transparent,
                # which lets rays see/accumulate the back hemisphere and blurs
                # the learned appearance compared to NCL validation.
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {
                        "type": "rgb",
                        "value": [0.0, 0.0, 0.0],
                    },
                },
                "emitter": {"type": "area"},
            }
        }
    emitter_scene_dict = xml_to_dict(
        args.emitter_path,
        to_world_transform,
        normalize_mode=args.normalize_mode,
    )
    # xml_to_dict may key top-level nodes by their id (e.g. sensor id "Camera-camera"),
    # so remove non-emitter scene controls by element type, not just literal key names.
    keys_to_remove = []
    for key, value in emitter_scene_dict.items():
        if key in {"sensor", "integrator"}:
            keys_to_remove.append(key)
            continue
        if isinstance(value, dict) and value.get("type") in {"perspective", "thinlens", "orthographic", "spherical", "telecentric", "path"}:
            keys_to_remove.append(key)
    for key in keys_to_remove:
        emitter_scene_dict.pop(key, None)
    return emitter_scene_dict


def _strip_internal_metadata(value):
    if isinstance(value, dict):
        return {
            key: _strip_internal_metadata(item)
            for key, item in value.items()
            if not str(key).startswith("__")
        }
    if isinstance(value, list):
        return [_strip_internal_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_internal_metadata(item) for item in value)
    return value


def _load_connector_scene_for_scene_cli(
    args: argparse.Namespace,
    *,
    emitter_scene_dict: dict,
    emitter_translate: list[float],
    scale: list[float] | None = None,
) -> dict | None:
    if _uses_sphere_shell_mode(args) and getattr(args, "connector_path", None) and not getattr(args, "emitter_path", None):
        raise ValueError(
            "--sphere_shell_mode requires --emitter_path when --connector_path is used for connector anchoring."
        )
    scale_use = list(scale) if scale is not None else list(args.scale)
    connector_args = copy.copy(args)
    connector_args.scale = scale_use
    connector_info = _shared_load_connector_scene_dict(
        connector_args,
        emitter_scene_dict=emitter_scene_dict,
        emitter_translate=emitter_translate,
    )
    if connector_info is None:
        return None
    scene_dict = _strip_internal_metadata(connector_info["scene_dict"])
    return {
        **connector_info,
        "scene_dict": scene_dict,
    }


def _attach_prefixed_connector_to_scene(
    *,
    scene_dict: dict,
    connector_scene_dict: dict,
    emitter_name: str,
) -> dict:
    prefix = _sanitize_prefix(f"{emitter_name}_connector")
    remapped_connector = _prefix_scene_dict(connector_scene_dict, prefix, set(scene_dict.keys()))
    for key, value in remapped_connector.items():
        scene_dict[key] = value
    return remapped_connector


def _validate_max_distance_if_needed(
    args: argparse.Namespace,
    *,
    scene_for_ratio: mi.Scene | None,
    emitter_translate: list[float],
    scale: list[float] | None = None,
) -> None:
    if args.emitter_only:
        print("Emitter-only mode: skipping max-distance check against scene geometry.")
        return

    scale_use = list(scale) if scale is not None else list(args.scale)
    if _uses_sphere_shell_mode(args):
        lum_center_world, lum_radius_world, _ = _compute_runtime_emitter_sphere(
            args,
            emitter_translate=emitter_translate,
            scale=scale_use,
        )
        max_distance = max_distance_to_scene(scene_for_ratio, lum_center_world)
        ratio = max_distance / float(2.0 * lum_radius_world)
    else:
        ratio, lum_radius_world, _ = compute_emitter_max_distance_ratio(
            scene_for_ratio,
            args.emitter_path,
            translate=emitter_translate,
            scale=scale_use,
            normalize_mode=args.normalize_mode,
        )
    if lum_radius_world > 0:
        print(
            "Luminaire radius: {:.6f}, Max distance ratio: {:.6f}x".format(
                lum_radius_world, ratio
            )
        )
        if ratio > float(args.max_distance):
            raise ValueError(
                "Max distance ratio {:.6f}x exceeds --max_distance {:.6f}.".format(
                    ratio, float(args.max_distance)
                )
            )
    else:
        print("Warning: Could not compute max distance to scene bounding sphere edge (invalid bbox).")

    if not args.importance_sampling_ckpt_path:
        return

    lum_center_world, lum_radius_world_det, _ = _compute_runtime_emitter_sphere(
        args,
        emitter_translate=emitter_translate,
        scale=scale_use,
    )
    lum_center_world = np.asarray(lum_center_world, dtype=np.float32).reshape(3)
    lum_radius_world_det = float(lum_radius_world_det)
    if lum_radius_world_det <= 0.0:
        raise ValueError(
            "[ImportanceSampling][MaxDistance] Failed to compute valid luminaire radius "
            f"for deterministic bbox check (radius={lum_radius_world_det})."
        )

    scene_bbox = scene_for_ratio.bbox()
    bmin = np.array(
        [float(scene_bbox.min.x), float(scene_bbox.min.y), float(scene_bbox.min.z)],
        dtype=np.float32,
    )
    bmax = np.array(
        [float(scene_bbox.max.x), float(scene_bbox.max.y), float(scene_bbox.max.z)],
        dtype=np.float32,
    )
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
    corner_dists = np.linalg.norm(corners - lum_center_world[None, :], axis=1)
    max_corner_dist = float(np.max(corner_dists)) if corner_dists.size > 0 else 0.0
    ratio_bbox = max_corner_dist / float(2.0 * lum_radius_world_det)
    allowed_ratio = float(args.max_distance)
    print(
        "[ImportanceSampling][MaxDistance] Deterministic bbox-corner ratio: {:.6f}x (allowed {:.6f}x)".format(
            ratio_bbox,
            allowed_ratio,
        )
    )
    if ratio_bbox > allowed_ratio:
        scene_src = str(args.scene_path) if args.scene_path else "cornell_box"
        raise ValueError(
            "[ImportanceSampling][MaxDistance] Scene points can exceed trained distance support. "
            "scene='{}', ratio_bbox={:.6f}x, allowed={:.6f}x, max_corner_distance={:.6f}, "
            "luminaire_radius={:.6f}. Suggested fixes: increase --max_distance, reduce scene scale/range, "
            "or move the luminaire closer to scene geometry.".format(
                scene_src,
                ratio_bbox,
                allowed_ratio,
                max_corner_dist,
                lum_radius_world_det,
            )
        )


def _attach_prefixed_emitter_to_scene(
    *,
    scene_dict: dict,
    emitter_scene_dict: dict,
    emitter_name: str,
) -> tuple[str, str, dict]:
    prefix = _sanitize_prefix(emitter_name)
    remapped_emitter = _prefix_scene_dict(emitter_scene_dict, prefix, set(scene_dict.keys()))
    if len(remapped_emitter) != 1:
        raise ValueError(
            f"Emitter scene must have exactly one top-level element. This has {len(remapped_emitter)}"
        )
    shape_key = next(iter(remapped_emitter))
    if "emitter" not in remapped_emitter[shape_key]:
        raise ValueError("Top-level element of emitter scene must be an emitter.")

    custom_emitter = remapped_emitter[shape_key]["emitter"]
    custom_emitter_id = f"{prefix}_custom_emitter"
    custom_emitter["id"] = custom_emitter_id
    remapped_emitter[shape_key]["emitter"] = custom_emitter

    for key in remapped_emitter:
        scene_dict[key] = remapped_emitter[key]
    return shape_key, custom_emitter_id, remapped_emitter


def _configure_sensor_scene(scene_dict: dict, args: argparse.Namespace) -> tuple[str, int, int]:
    sensor_keys = _find_sensor_keys(scene_dict)
    if not sensor_keys:
        raise ValueError(f"No sensor found in scene file: {args.scene_path}")
    if len(sensor_keys) > 1:
        print(f"Warning: multiple sensors found, updating only '{sensor_keys[0]}'")
    sensor_key = sensor_keys[0]

    _update_sensor_film(scene_dict[sensor_key], args.width, args.height)
    film = scene_dict[sensor_key].get("film", {})
    width = film.get("width", None) or args.width
    height = film.get("height", None) or args.height
    if width is None or height is None:
        raise ValueError("Film width/height missing; provide --width/--height or define them in scene_path.")
    width = int(width)
    height = int(height)

    sensor_type = scene_dict[sensor_key].get("type")
    if args.fov is not None:
        if sensor_type in {"perspective", "thinlens"}:
            scene_dict[sensor_key]["fov"] = float(args.fov)
        else:
            print(f"Warning: --fov ignored for sensor type '{sensor_type}'.")
    if args.fov_axis is not None:
        if sensor_type in {"perspective", "thinlens"}:
            scene_dict[sensor_key]["fov_axis"] = str(args.fov_axis)
        else:
            print(f"Warning: --fov_axis ignored for sensor type '{sensor_type}'.")
    if args.fov is None and args.emitter_only and args.n_views is not None:
        if sensor_type in {"perspective", "thinlens"}:
            scene_dict[sensor_key]["fov"] = 60.0
            if args.fov_axis is None:
                scene_dict[sensor_key]["fov_axis"] = "y"
        else:
            print("Warning: default fov ignored for non-perspective sensor.")
    return sensor_key, width, height


def _compute_render_geometry(
    args: argparse.Namespace,
    *,
    emitter_translate: list[float],
    scale: list[float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray, np.ndarray, float]:
    scale_use = list(scale) if scale is not None else list(args.scale)
    sphere_center, sphere_radius, base_radius = _compute_runtime_emitter_sphere(
        args,
        emitter_translate=emitter_translate,
        scale=scale_use,
    )
    if sphere_radius <= 0.0:
        emitter_label = args.emitter_path if args.emitter_path else "sphere_shell"
        raise ValueError(f"Invalid bounding sphere radius for emitter={emitter_label}")

    shell_center = sphere_center
    shell_radius = sphere_radius * SPHERE_RADIUS_SHELL_MULTIPLIER
    print(
        "[Luminaire] translated bbox center in world coords: ({:.6f}, {:.6f}, {:.6f}) "
        "(scale={}, translate={})".format(
            float(shell_center[0]), float(shell_center[1]), float(shell_center[2]),
            list(scale_use), list(emitter_translate),
        )
    )

    if sphere_radius > 0.0 and base_radius > 0.0:
        computed_comp = base_radius / sphere_radius
    else:
        computed_comp = 1.0
    radius_compensation = computed_comp if args.apply_radius_compensation else 1.0
    print(
        "Radius compensation (base/current): {:.6f} / {:.6f} = {:.6f}".format(
            base_radius, sphere_radius, computed_comp
        )
    )

    bbox_min = shell_center - shell_radius
    bbox_max = shell_center + shell_radius
    bbox_span = bbox_max - bbox_min
    bbox_span = np.where(bbox_span == 0, 1.0, bbox_span)
    return sphere_center, sphere_radius, shell_center, shell_radius, bbox_min, bbox_span, radius_compensation


def _resolve_camera_views(
    args: argparse.Namespace,
    *,
    scene_dict: dict,
    sensor_key: str,
    emitter_scene_dict: dict,
    scene_center: list[float] | None,
    auto_camera_target: list[float],
    auto_camera_radius: float,
) -> tuple[bool, list[float] | None, list[list[float] | None], list[int], list[float], bool]:
    scene_origin, scene_target, scene_up = _extract_scene_camera_pose(scene_dict, sensor_key)
    scene_origin_np = np.asarray(scene_origin, dtype=np.float32)
    scene_target_np = np.asarray(scene_target, dtype=np.float32)
    origin_translate = (
        np.asarray(args.camera_origin_translate, dtype=np.float32).reshape(3)
        if args.camera_origin_translate is not None
        else np.zeros(3, dtype=np.float32)
    )
    target_translate = (
        np.asarray(args.camera_target_translate, dtype=np.float32).reshape(3)
        if args.camera_target_translate is not None
        else np.zeros(3, dtype=np.float32)
    )
    up_translate = (
        np.asarray(args.camera_up_translate, dtype=np.float32).reshape(3)
        if args.camera_up_translate is not None
        else np.zeros(3, dtype=np.float32)
    )
    update_camera = (
        args.n_views is not None
        or args.camera_origin is not None
        or args.camera_target is not None
        or args.camera_up is not None
        or args.camera_origin_translate is not None
        or args.camera_target_translate is not None
        or args.camera_up_translate is not None
    )
    target = None
    if update_camera:
        uses_scene_pose_target = False
        if args.camera_target is not None:
            target = [float(v) for v in args.camera_target]
        elif args.n_views is not None:
            target = auto_camera_target
        elif (
            args.camera_origin_translate is not None
            or args.camera_target_translate is not None
            or args.camera_up is not None
            or args.camera_up_translate is not None
        ):
            target = [float(v) for v in scene_target_np]
            uses_scene_pose_target = True
        else:
            target = _camera_target(args, emitter_scene_dict, scene_center)
        target_np = np.asarray(target, dtype=np.float32)
        if uses_scene_pose_target:
            # The scene sensor only provides an orientation basis after XML parsing.
            # When translating the origin, move this synthetic look-at point by the
            # same delta so the camera keeps its original forward direction.
            target_np = target_np + origin_translate
        target = (target_np + target_translate).tolist()

    up = (
        np.asarray(args.camera_up, dtype=np.float32).reshape(3)
        if args.camera_up is not None
        else np.asarray(scene_up, dtype=np.float32)
    )
    up = (up + up_translate).tolist()
    if args.n_views is not None:
        dirs = fibonacci_sphere(args.n_views)
        camera_radius = float(args.camera_radius) if args.camera_radius is not None else auto_camera_radius
        all_camera_origins = (
            np.asarray(target, dtype=np.float32)[None, :]
            + camera_radius * np.asarray(dirs, dtype=np.float32)
            + origin_translate[None, :]
        ).tolist()
        if args.view_idx is not None:
            camera_origins = [all_camera_origins[int(args.view_idx)]]
            camera_indices = [int(args.view_idx)]
        else:
            camera_origins = all_camera_origins
            camera_indices = list(range(len(all_camera_origins)))
    elif args.camera_origin is not None:
        camera_origins = (
            np.asarray(args.camera_origin, dtype=np.float32).reshape(-1, 3) + origin_translate[None, :]
        ).tolist()
        camera_indices = list(range(len(camera_origins)))
    elif update_camera:
        camera_origins = [(scene_origin_np + origin_translate).tolist()]
        camera_indices = [0]
    else:
        camera_origins = [None]
        camera_indices = [0]

    use_resolved_up = bool(
        args.camera_up is not None
        or args.camera_up_translate is not None
        or (update_camera and args.n_views is None and args.camera_origin is None)
    )

    return update_camera, target, camera_origins, camera_indices, up, use_resolved_up


def _prepare_output_dirs(args: argparse.Namespace) -> tuple[Path, Path | None]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    intermediate_root = None
    if args.save_intermediate_spp:
        intermediate_root = out_dir / "intermediate"
        intermediate_root.mkdir(parents=True, exist_ok=True)
        print(f"Saving intermediate results to: {intermediate_root}")
    return out_dir, intermediate_root


def _jsonify(value):
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _format_elapsed_seconds(total_seconds: float) -> str:
    total_seconds = max(0.0, float(total_seconds))
    hours, rem = divmod(total_seconds, 3600.0)
    minutes, seconds = divmod(rem, 60.0)
    if hours >= 1.0:
        return f"{int(hours)}h {int(minutes)}m {seconds:.3f}s"
    if minutes >= 1.0:
        return f"{int(minutes)}m {seconds:.3f}s"
    return f"{seconds:.3f}s"


def _save_render_metadata(
    out_dir: Path,
    args: argparse.Namespace,
    *,
    first_hit_config: dict | None,
) -> None:
    payload = {
        "args": _jsonify(vars(args)),
    }
    if first_hit_config is not None:
        payload["first_hit"] = _jsonify(first_hit_config)
    metadata_path = out_dir / "render_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print(f"Saved render metadata to {metadata_path}")


def _save_first_hit_marker_exr(out_dir: Path, *, first_hit_config: dict | None) -> None:
    if first_hit_config is None:
        return
    width, height = [int(v) for v in first_hit_config["film_size"]]
    px, py = [int(v) for v in first_hit_config["pixel_xy_internal"]]
    marker = np.zeros((height, width, 3), dtype=np.float32)

    # Draw a small cross centered at the traced internal pixel.
    cross_radius = 3
    for dx in range(-cross_radius, cross_radius + 1):
        xx = px + dx
        if 0 <= xx < width and 0 <= py < height:
            marker[py, xx, :] = [20.0, 1.0, 1.0]
    for dy in range(-cross_radius, cross_radius + 1):
        yy = py + dy
        if 0 <= px < width and 0 <= yy < height:
            marker[yy, px, :] = [20.0, 1.0, 1.0]
    if 0 <= px < width and 0 <= py < height:
        marker[py, px, :] = [50.0, 50.0, 50.0]

    out_file = out_dir / "first_hit_marker.exr"
    save_exr(str(out_file), marker, flip_y=False)
    print(
        "Saved first-hit marker to {} (pixel_input={}, pixel_internal={})".format(
            out_file,
            first_hit_config.get("pixel_xy_input"),
            first_hit_config.get("pixel_xy_internal"),
        )
    )


def _build_integrator_dict(
    args: argparse.Namespace,
    *,
    integrator_type: str,
    custom_emitter_id: str,
    emitter_translate: list[float],
    center_vec: list[float],
    emitter_radius: float,
    bbox_min_vec: list[float],
    bbox_span_vec: list[float],
    radius_compensation: float,
    first_hit_config: dict | None = None,
    instance_emitter_ids: list[str] | None = None,
    instance_centers: list[list[float]] | None = None,
    instance_bbox_mins: list[list[float]] | None = None,
    instance_bbox_spans: list[list[float]] | None = None,
    instance_emitter_radii: list[float] | None = None,
    instance_radius_compensations: list[float] | None = None,
) -> dict:
    resolved_max_batch = int(getattr(args, "max_batch", 2**18) or 2**18)
    resolved_is_max_batch = getattr(args, "is_max_batch", None)
    if resolved_is_max_batch is not None:
        resolved_is_max_batch = int(resolved_is_max_batch)
    integrator_dict = {
        "type": str(integrator_type),
        "max_depth": args.max_depth,
        "rr_depth": args.rr_depth,
        "emitter_id": custom_emitter_id,
        "max_batch": resolved_max_batch,
        "distilled_ckpt_path": args.distilled_ckpt_path,
        "tcnn_config_path": args.tcnn_config_path,
        "drjit_config_path": args.drjit_config_path,
        "teacher_nf_experiment_dir": args.teacher_nf_experiment_dir,
        "teacher_photon_experiment_dir": args.teacher_photon_experiment_dir,
        "teacher_binning_experiment_dir": args.teacher_binning_experiment_dir,
        "teacher_hemisphere_tcnn_config_path": args.teacher_hemisphere_tcnn_config_path,
        "teacher_eval_tile_size": args.teacher_eval_tile_size,
        "normalize_mode": args.normalize_mode,
        "sphere_shell_mode": bool(getattr(args, "sphere_shell_mode", False)),
        "geometry_cull": bool(getattr(args, "geometry_cull", False)),
        "emitter_scale": args.scale,
        "emitter_translate": emitter_translate,
        "bbox_min": bbox_min_vec,
        "bbox_span": bbox_span_vec,
        "center": center_vec,
        "emitter_radius": float(emitter_radius),
        "max_distance_ratio": float(args.max_distance),
        "emitter_path": args.emitter_path,
        "radiance_scale": args.radiance_scale,
        "radius_compensation": radius_compensation,
        "importance_sampling_mode": args.importance_sampling_mode,
        "importance_sampling_ckpt_path": args.importance_sampling_ckpt_path,
        "importance_sampling_ckpt_state": args.importance_sampling_ckpt_state,
        "importance_sampling_rgb_estimator": args.importance_sampling_rgb_estimator,
        "biased_grid_lookup_mode": getattr(args, "biased_grid_lookup_mode", "piecewise"),
        "biased_bsdf_eval_mode": getattr(args, "biased_bsdf_eval_mode", "distilled"),
        "debug_mode": getattr(args, "debug_mode", "none"),
        "nee_contribution_clamp": float(args.nee_contribution_clamp),
        "coords_dir": args.coords_dir or "auto",
        "dir_space": args.dir_space,
        "dir_frame_mode": args.dir_frame_mode or "auto",
        "student_arch": args.student_arch,
        "tcnn_input_mode": args.tcnn_input_mode,
        "output_teacher_components": bool(args.output_teacher_components),
        "collect_query_stats": bool(getattr(args, "enable_query_stats", False)),
    }
    if resolved_is_max_batch is not None:
        integrator_dict["is_max_batch"] = resolved_is_max_batch
    if args.normal_conditioning_mode is not None:
        integrator_dict["normal_conditioning_mode"] = args.normal_conditioning_mode
    if args.tcnn_input_dim is not None:
        integrator_dict["tcnn_input_dim"] = int(args.tcnn_input_dim)
    if args.encoding is not None:
        integrator_dict["encoding"] = str(args.encoding)
    if args.n_levels is not None:
        integrator_dict["n_levels"] = int(args.n_levels)
    if args.n_features is not None:
        integrator_dict["n_features"] = int(args.n_features)
    if args.pos_octaves is not None:
        integrator_dict["pos_octaves"] = int(args.pos_octaves)
    if args.dir_octaves is not None:
        integrator_dict["dir_octaves"] = int(args.dir_octaves)
    if args.hidden_dim is not None:
        integrator_dict["hidden_dim"] = int(args.hidden_dim)
    if args.n_layers is not None:
        integrator_dict["n_layers"] = int(args.n_layers)
    photon_override_keys = (
        "photon_knn_k",
        "photon_knn_search_k",
        "photon_use_hemisphere_filter",
        "photon_two_sided_emitters",
        "photon_allow_k_eff",
        "photon_kdtree_workers",
        "photon_px_estimator",
        "photon_fixed_radius",
        "photon_fixed_radius_auto_k",
        "photon_fixed_radius_auto_samples",
        "photon_fixed_radius_auto_quantile",
        "photon_fixed_radius_auto_hemisphere_keep_prob",
        "photon_fixed_radius_auto_min",
    )
    for key in photon_override_keys:
        value = getattr(args, key, None)
        if value is not None:
            integrator_dict[key] = value
    if first_hit_config is not None:
        integrator_dict["first_hit_mode"] = True
        integrator_dict["first_hit_anchor_point"] = first_hit_config["first_hit_point"]
        integrator_dict["first_hit_anchor_normal"] = first_hit_config["first_hit_normal"]
        integrator_dict["first_hit_target"] = first_hit_config["first_hit_target"]
    if instance_emitter_ids is not None and len(instance_emitter_ids) > 1:
        integrator_dict["instance_emitter_ids"] = json.dumps(list(instance_emitter_ids))
        integrator_dict["instance_centers"] = json.dumps([list(v) for v in instance_centers])
        integrator_dict["instance_bbox_mins"] = json.dumps([list(v) for v in instance_bbox_mins])
        integrator_dict["instance_bbox_spans"] = json.dumps([list(v) for v in instance_bbox_spans])
        integrator_dict["instance_emitter_radii"] = json.dumps([float(v) for v in instance_emitter_radii])
        integrator_dict["instance_radius_compensations"] = json.dumps(
            [float(v) for v in instance_radius_compensations]
        )
    return integrator_dict


def _build_integrators(args: argparse.Namespace, integrator_dict: dict):
    integrator_props = dict(integrator_dict)
    integrator_props["teacher_component_output_mode"] = "radiance"
    print(f"[Integrator] loading custom integrator type={integrator_props['type']}")
    integrator_type = str(integrator_props.get("type", "") or "")
    if integrator_type == "mypath":
        props = mi.Properties(integrator_type)
        for key, value in integrator_props.items():
            if value is None or key == "type":
                continue
            props[key] = value
        from .integrator import CustomPath

        path_eval_integrator = CustomPath(props)
    else:
        path_eval_integrator = mi.load_dict(integrator_props)
    if args.output_teacher_components and (not args.render_gt) and (not args.distilled_ckpt_path):
        print("[TeacherNF] output_teacher_components enabled: extracting teacher components from one render pass.")
    return path_eval_integrator


def _render_views(
    args: argparse.Namespace,
    *,
    scene_dict: dict,
    sensor_key: str,
    update_camera: bool,
    target: list[float] | None,
    up: list[float],
    camera_origins: list[list[float] | None],
    camera_indices: list[int],
    use_resolved_up: bool,
    out_dir: Path,
    intermediate_root: Path | None,
    path_eval_integrator,
    batch_spp: int,
    n_crops_per_batch: int | None,
) -> None:
    component_suffixes = [
        "teacher_px",
        "teacher_pomega",
        "teacher_pomega_over_kdir",
        "teacher_invcos",
    ]

    n_runs = int(getattr(args, "n_runs", 1) or 1)
    for run_idx in range(n_runs):
        run_seed = int(args.seed) + run_idx
        seed_suffix = f"_seed{run_seed}" if n_runs > 1 else ""
        run_start = time.perf_counter()
        print(f"\n{'#'*60}")
        print(f"Rendering run {run_idx + 1}/{n_runs} with seed {run_seed}")
        print(f"{'#'*60}\n")

        for render_idx, (cam_idx, origin) in enumerate(zip(camera_indices, camera_origins)):
            print(f"\n{'='*60}")
            print(
                f"Rendering view {render_idx+1}/{len(camera_origins)} "
                f"(camera idx {cam_idx}, seed {run_seed})"
            )
            print(f"{'='*60}\n")

            if update_camera and origin is not None:
                rel = np.asarray(origin, dtype=np.float32) - np.asarray(target, dtype=np.float32)
                rel_n = rel / (np.linalg.norm(rel) + 1e-12)
                if use_resolved_up:
                    up_ = [float(v) for v in up]
                else:
                    up_ = [0.0, 0.0, 1.0] if np.allclose(rel_n, [0.0, 1.0, 0.0], atol=1e-4) else [0.0, 1.0, 0.0]
                scene_dict[sensor_key]["to_world"] = mi.ScalarTransform4f.look_at(
                    origin=origin, target=target, up=up_
                )

            scene = mi.load_dict(_shared_prepare_scene_dict_for_runtime_load(scene_dict))

            intermediate_dir = None
            if intermediate_root is not None:
                if n_runs > 1:
                    intermediate_dir = intermediate_root / f"seed{run_seed}"
                    if len(camera_origins) > 1 or (args.n_views is not None and args.view_idx is not None):
                        intermediate_dir = intermediate_dir / f"cam{cam_idx:03d}"
                elif len(camera_origins) > 1 or (args.n_views is not None and args.view_idx is not None):
                    intermediate_dir = intermediate_root / f"cam{cam_idx:03d}"
                else:
                    intermediate_dir = intermediate_root
                intermediate_dir.mkdir(parents=True, exist_ok=True)

            local_image = render(
                scene,
                int(args.spp),
                batch_spp,
                run_seed,
                integrator=path_eval_integrator,
                intermediate_out_dir=intermediate_dir,
                quiet=False,
                n_crops_per_batch=n_crops_per_batch,
                prewarm=bool(getattr(args, "prewarm", False)),
            )

            if len(camera_origins) > 1 or (args.n_views is not None and args.view_idx is not None):
                base_name = f"{args.emitter_name}_cam{cam_idx:03d}"
            else:
                base_name = f"{args.emitter_name}"
            image_ch = int(local_image.shape[-1]) if local_image.ndim == 3 else 1
            if image_ch >= 3:
                radiance_image = local_image[..., :3]
            else:
                radiance_image = np.repeat(local_image[..., None], 3, axis=-1) if local_image.ndim == 2 else np.repeat(local_image, 3, axis=-1)
            out_file = out_dir / f"{base_name}_{args.spp}spp{seed_suffix}.exr"
            save_exr(str(out_file), radiance_image, flip_y=False)
            print(f"Saved to {out_file}")

            if args.output_teacher_components and (not args.render_gt) and (not args.distilled_ckpt_path):
                expected_aov_channels = 12
                if image_ch == 3 + expected_aov_channels:
                    aov_offset = 3
                elif image_ch == 4 + expected_aov_channels:
                    aov_offset = 4
                else:
                    print(
                        "[Warn] Expected 15 or 16 channels (RGB [+A] + 12 teacher AOVs) when "
                        f"--output_teacher_components is set, got {image_ch}. Skipping component saves."
                    )
                    aov_offset = None

                if aov_offset is not None:
                    for comp_idx, suffix in enumerate(component_suffixes):
                        start = aov_offset + (comp_idx * 3)
                        end = start + 3
                        comp_image = local_image[..., start:end]
                        comp_out_file = out_dir / f"{base_name}_{suffix}_{args.spp}spp{seed_suffix}.exr"
                        save_exr(str(comp_out_file), comp_image, flip_y=False)
                        print(f"Saved teacher component ({suffix}) to {comp_out_file}")

        run_seconds = time.perf_counter() - run_start
        print(
            f"[Render] run {run_idx + 1}/{n_runs} seed={run_seed} total_render_time="
            f"{_format_elapsed_seconds(run_seconds)}"
        )


def main(
    args: argparse.Namespace,
    *,
    integrator_type: str = "mypath",
    batch_spp: int | None = None,
    max_load: int | None = None,
    n_crops_per_batch: int | None = None,
) -> None:
    ckpt_student_arch = _read_checkpoint_student_arch(args.distilled_ckpt_path) if getattr(args, "distilled_ckpt_path", "") else None
    requested_student_arch = str(getattr(args, "student_arch", "auto") or "auto").strip().lower()
    effective_student_arch = (
        ckpt_student_arch
        if requested_student_arch in {"", "auto", "none"}
        else requested_student_arch
    )
    if args.distilled_ckpt_path and _is_ncl_appearance_arch_name(effective_student_arch) and not _uses_sphere_shell_mode(args):
        raise ValueError(
            "NCL appearance checkpoints require --sphere_shell_mode because they are trained on sphere-shell data."
        )
    if _uses_geometry_cull(args):
        if not _uses_sphere_shell_mode(args):
            raise ValueError("--geometry_cull requires --sphere_shell_mode.")
        if not args.emitter_path:
            raise ValueError("--geometry_cull requires --emitter_path.")
        if integrator_type != "mypath":
            raise ValueError(
                "--geometry_cull is only supported by the torch CustomPath integrator "
                "(integrator_type='mypath')."
            )
        if not _is_ncl_appearance_arch_name(effective_student_arch):
            raise ValueError(
                "--geometry_cull currently supports only sphere-shell appearance models "
                "(student_arch='ncl_appearance' or 'paper_mlp')."
            )
    if _uses_sphere_shell_mode(args):
        if args.connector_path and not args.emitter_path:
            raise ValueError(
                "--emitter_path is required in --sphere_shell_mode when --connector_path is used."
            )
    elif not args.emitter_path:
        raise ValueError("--emitter_path is required unless --sphere_shell_mode is set.")
    if batch_spp is None:
        batch_spp = min(64, int(args.spp))
    if max_load is None:
        max_load = 256 * 256 * 128
    if getattr(args, "max_batch", None) is None:
        auto_max_batch = ((int(max_load) // 16) // 1024) * 1024
        args.max_batch = int(min(262144, max(32768, auto_max_batch)))

    scene_dict, scene_center, scene_for_ratio = _load_scene_dict_and_center(args)

    instances = _parse_instances_arg(args)
    n_instances = len(instances)
    if _uses_geometry_cull(args) and n_instances != 1:
        raise ValueError(
            f"--geometry_cull currently supports only single-instance luminaires (got n_instances={n_instances})."
        )
    if n_instances > 1 and integrator_type != "mypath":
        raise NotImplementedError(
            f"Multi-instance luminaire (N={n_instances}) is only supported by the torch CustomPath "
            f"integrator (integrator_type='mypath'). Got integrator_type='{integrator_type}'."
        )

    per_instance: list[dict] = []
    first_remapped_emitter_scene: dict | None = None
    for i, inst in enumerate(instances):
        emitter_translate_i = _resolve_emitter_translate(
            scene_center,
            inst["translate"],
            translate_absolute=bool(getattr(args, "translate_absolute", False)),
        )
        scale_i = inst["scale"]
        emitter_scene_dict_i = _load_emitter_scene_dict(args, emitter_translate_i, scale=scale_i)

        connector_info_i = _load_connector_scene_for_scene_cli(
            args,
            emitter_scene_dict=emitter_scene_dict_i,
            emitter_translate=emitter_translate_i,
            scale=scale_i,
        )
        instance_name = args.emitter_name if n_instances == 1 else f"{args.emitter_name}_{i:02d}"
        if connector_info_i is not None:
            _attach_prefixed_connector_to_scene(
                scene_dict=scene_dict,
                connector_scene_dict=_shared_copy_scene_tree(connector_info_i["scene_dict"]),
                emitter_name=instance_name,
            )
        _validate_max_distance_if_needed(
            args,
            scene_for_ratio=scene_for_ratio,
            emitter_translate=emitter_translate_i,
            scale=scale_i,
        )

        shape_key_i, custom_emitter_id_i, remapped_emitter_scene_i = _attach_prefixed_emitter_to_scene(
            scene_dict=scene_dict,
            emitter_scene_dict=emitter_scene_dict_i,
            emitter_name=instance_name,
        )
        if i == 0:
            first_remapped_emitter_scene = remapped_emitter_scene_i

        (
            _,
            sphere_radius_i,
            shell_center_i,
            shell_radius_i,
            bbox_min_i,
            bbox_span_i,
            radius_compensation_i,
        ) = _compute_render_geometry(args, emitter_translate=emitter_translate_i, scale=scale_i)

        per_instance.append({
            "translate": emitter_translate_i,
            "scale": scale_i,
            "shape_key": shape_key_i,
            "custom_emitter_id": custom_emitter_id_i,
            "sphere_radius": float(sphere_radius_i),
            "shell_center": shell_center_i,
            "shell_radius": float(shell_radius_i),
            "bbox_min": bbox_min_i,
            "bbox_span": bbox_span_i,
            "radius_compensation": float(radius_compensation_i),
        })

    sensor_key, _, _ = _configure_sensor_scene(scene_dict, args)

    inst0 = per_instance[0]
    if n_instances == 1:
        auto_camera_target = inst0["shell_center"].tolist()
        auto_camera_radius = inst0["shell_radius"] * 2.0
    else:
        all_centers = np.stack([p["shell_center"] for p in per_instance], axis=0)
        all_mins = np.stack([p["bbox_min"] for p in per_instance], axis=0)
        all_spans = np.stack([p["bbox_span"] for p in per_instance], axis=0)
        auto_camera_target = all_centers.mean(axis=0).tolist()
        enclosing_radius = float(np.linalg.norm(
            all_mins.min(axis=0) - all_spans.max(axis=0) - np.asarray(auto_camera_target, dtype=np.float32)
        ))
        auto_camera_radius = max(
            enclosing_radius,
            float(max(p["shell_radius"] for p in per_instance) * 2.0),
        )
    first_hit_config = None
    if args.first_hit_render_xy is not None:
        first_hit_config = _compute_first_hit_anchor(args, luminaire_center=auto_camera_target)
        _configure_first_hit_render_sensor(
            scene_dict,
            sensor_key=sensor_key,
            first_hit_config=first_hit_config,
        )
    update_camera, target, camera_origins, camera_indices, up, use_resolved_up = _resolve_camera_views(
        args,
        scene_dict=scene_dict,
        sensor_key=sensor_key,
        emitter_scene_dict=first_remapped_emitter_scene,
        scene_center=scene_center,
        auto_camera_target=auto_camera_target,
        auto_camera_radius=auto_camera_radius,
    )
    out_dir, intermediate_root = _prepare_output_dirs(args)
    _save_render_metadata(out_dir, args, first_hit_config=first_hit_config)
    _save_first_hit_marker_exr(out_dir, first_hit_config=first_hit_config)

    integrator_dict = _build_integrator_dict(
        args,
        integrator_type=integrator_type,
        custom_emitter_id=inst0["custom_emitter_id"],
        emitter_translate=inst0["translate"],
        center_vec=inst0["shell_center"].tolist(),
        emitter_radius=inst0["sphere_radius"],
        bbox_min_vec=inst0["bbox_min"].tolist(),
        bbox_span_vec=inst0["bbox_span"].tolist(),
        radius_compensation=inst0["radius_compensation"],
        first_hit_config=first_hit_config,
        instance_emitter_ids=[p["custom_emitter_id"] for p in per_instance] if n_instances > 1 else None,
        instance_centers=[p["shell_center"].tolist() for p in per_instance] if n_instances > 1 else None,
        instance_bbox_mins=[p["bbox_min"].tolist() for p in per_instance] if n_instances > 1 else None,
        instance_bbox_spans=[p["bbox_span"].tolist() for p in per_instance] if n_instances > 1 else None,
        instance_emitter_radii=[p["sphere_radius"] for p in per_instance] if n_instances > 1 else None,
        instance_radius_compensations=[p["radius_compensation"] for p in per_instance] if n_instances > 1 else None,
    )
    path_eval_integrator = _build_integrators(args, integrator_dict)
    _render_views(
        args,
        scene_dict=scene_dict,
        sensor_key=sensor_key,
        update_camera=update_camera,
        target=target,
        up=up,
        camera_origins=camera_origins,
        camera_indices=camera_indices,
        use_resolved_up=use_resolved_up,
        out_dir=out_dir,
        intermediate_root=intermediate_root,
        path_eval_integrator=path_eval_integrator,
        batch_spp=batch_spp,
        n_crops_per_batch=n_crops_per_batch,
    )
    if hasattr(path_eval_integrator, "report_timing_summary"):
        path_eval_integrator.report_timing_summary()
    if hasattr(path_eval_integrator, "report_student_bbox_stats"):
        path_eval_integrator.report_student_bbox_stats()
    if hasattr(path_eval_integrator, "report_importance_sampling_query_stats"):
        path_eval_integrator.report_importance_sampling_query_stats()


def _postprocess_and_validate_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    *,
    integrator_profile: str = "default",
) -> tuple[int, int, int | None]:
    drjit_debug = bool(getattr(args, "drjit_debug", False))
    dr.set_flag(dr.JitFlag.Debug, drjit_debug)
    if drjit_debug:
        print("[DrJit] Debug mode enabled (extra checks, slower execution).")

    symbolic_enabled = (integrator_profile == "drjit_mesh")
    if not symbolic_enabled:
        dr.set_flag(dr.JitFlag.SymbolicLoops, False)
        dr.set_flag(dr.JitFlag.SymbolicConditionals, False)
        dr.set_flag(dr.JitFlag.SymbolicCalls, False)
    else:
        dr.set_flag(dr.JitFlag.SymbolicLoops, True)
        dr.set_flag(dr.JitFlag.SymbolicConditionals, True)
        symbolic_calls_mode = str(getattr(args, "drjit_symbolic_calls", "auto")).lower()
        dr.set_flag(dr.JitFlag.SymbolicCalls, symbolic_calls_mode != "off")
    if getattr(args, "batch_spp", None) is not None:
        req_batch_spp = int(args.batch_spp)
        if req_batch_spp <= 0:
            parser.error("--batch_spp must be > 0.")
        batch_spp = min(req_batch_spp, int(args.spp))
    else:
        batch_spp = min(64, int(args.spp))
    raw_n_crops = getattr(args, "n_crops_per_batch", None)
    if raw_n_crops is None:
        n_crops_per_batch: int | None = None
    else:
        n_crops_per_batch = int(raw_n_crops)
        if int(n_crops_per_batch) <= 0:
            parser.error("--n_crops_per_batch must be > 0.")
        args.n_crops_per_batch = int(n_crops_per_batch)
    args.n_runs = int(getattr(args, "n_runs", 1) or 1)
    if args.n_runs <= 0:
        parser.error("--n_runs must be > 0.")
    if getattr(args, "max_load", None) is not None:
        max_load = int(args.max_load)
        if max_load <= 0:
            parser.error("--max_load must be > 0.")
    else:
        if integrator_profile == "drjit_mesh":
            max_load = 256 * 256 * 64 * 16
        else:
            max_load = 256 * 256 * 64
            if getattr(args, "importance_sampling_mode", "auto") == "learned" or args.importance_sampling_ckpt_path:

                if getattr(args, "--importance_sampling_rgb_estimator", "unbiased"):
                    max_load = 256 * 256 * 128
                else:
                    max_load = 256 * 256 * 16

    if args.render_gt:
        print("Rendering ground truth; ignoring learned model paths.")
        args.distilled_ckpt_path = ""
        args.scene_path = args.gt_scene_path
        dr.set_flag(dr.JitFlag.SymbolicLoops, True)
        dr.set_flag(dr.JitFlag.SymbolicConditionals, True)
        dr.set_flag(dr.JitFlag.SymbolicCalls, True)
        if getattr(args, "batch_spp", None) is None:
            batch_spp = min(4096, int(args.spp))
        if getattr(args, "max_load", None) is None:
            max_load = 256 * 256 * 64 * 1024


    if getattr(args, "max_batch", None) is None:
        auto_max_batch = ((int(max_load) // 16) // 1024) * 1024
        auto_max_batch = min(262144, max(32768, auto_max_batch))
        args.max_batch = int(auto_max_batch)
    else:
        args.max_batch = int(args.max_batch)
    if int(args.max_batch) <= 0:
        parser.error("--max_batch must be > 0.")
    if getattr(args, "is_max_batch", None) is not None:
        args.is_max_batch = int(args.is_max_batch)
        if int(args.is_max_batch) <= 0:
            parser.error("--is_max_batch must be > 0.")

    is_max_batch_effective = int(args.is_max_batch) if getattr(args, "is_max_batch", None) is not None else int(args.max_batch)
    print(
        "[Runtime] batch_spp={batch_spp} n_crops_per_batch={n_crops_per_batch} "
        "max_load={max_load} max_batch={max_batch} is_max_batch={is_max_batch} "
        "query_stats={query_stats}".format(
            batch_spp=int(batch_spp),
            n_crops_per_batch=(
                "default (batch_spp)"
                if n_crops_per_batch is None
                else str(int(n_crops_per_batch))
            ),
            max_load=int(max_load),
            max_batch=int(args.max_batch),
            is_max_batch=is_max_batch_effective,
            query_stats=bool(getattr(args, "enable_query_stats", False)),
        )
    )

    if args.output_teacher_components and args.render_gt:
        print("[Warn] --output_teacher_components is ignored in --render_gt mode.")

    if not args.render_gt:
        ckpt_student_arch = _read_checkpoint_student_arch(args.distilled_ckpt_path) if args.distilled_ckpt_path else None
        requested_student_arch = str(getattr(args, "student_arch", "auto") or "auto").strip().lower()
        effective_student_arch = (
            ckpt_student_arch
            if requested_student_arch in {"", "auto", "none"}
            else requested_student_arch
        )
        if args.distilled_ckpt_path and _is_ncl_appearance_arch_name(effective_student_arch) and not _uses_sphere_shell_mode(args):
            parser.error(
                "NCL appearance checkpoints require --sphere_shell_mode because they are trained on sphere-shell data."
            )

        if integrator_profile == "drjit_mesh":
            if not args.distilled_ckpt_path:
                parser.error("--distilled_ckpt_path is required for the Dr.Jit mesh integrator.")
            if args.student_arch not in {"auto", "drjit"}:
                parser.error("--student_arch must be 'auto' or 'drjit' for the Dr.Jit mesh integrator.")
            if ckpt_student_arch is not None and ckpt_student_arch != "drjit":
                parser.error(
                    "The Dr.Jit mesh integrator profile was selected, but the checkpoint metadata resolved "
                    f"student_arch='{ckpt_student_arch}' instead of 'drjit'. "
                    "Use --student_arch auto to let this entrypoint select the correct integrator, "
                    "or pass a Dr.Jit checkpoint."
                )
            if args.teacher_nf_experiment_dir or args.teacher_photon_experiment_dir or args.teacher_binning_experiment_dir:
                parser.error("Teacher experiment directories are not supported by the Dr.Jit mesh integrator.")
            if args.teacher_hemisphere_tcnn_config_path:
                parser.error("--teacher_hemisphere_tcnn_config_path is not supported by the Dr.Jit mesh integrator.")
            if args.output_teacher_components:
                parser.error("--output_teacher_components is not supported by the Dr.Jit mesh integrator.")
            if args.importance_sampling_mode not in {"auto", "learned", "uniform_area", "uniform_hem", "uniform_sphcap"}:
                parser.error(
                    "--importance_sampling_mode must be one of "
                    "{'auto', 'learned', 'uniform_area', 'uniform_hem', 'uniform_sphcap'} "
                    "for the Dr.Jit mesh integrator."
                )
            photon_override_keys = (
                "photon_knn_k",
                "photon_knn_search_k",
                "photon_use_hemisphere_filter",
                "photon_two_sided_emitters",
                "photon_allow_k_eff",
                "photon_kdtree_workers",
                "photon_px_estimator",
                "photon_fixed_radius",
                "photon_fixed_radius_auto_k",
                "photon_fixed_radius_auto_samples",
                "photon_fixed_radius_auto_quantile",
                "photon_fixed_radius_auto_hemisphere_keep_prob",
                "photon_fixed_radius_auto_min",
            )
            for key in photon_override_keys:
                if getattr(args, key, None) is not None:
                    parser.error(f"--{key} is not supported by the Dr.Jit mesh integrator.")
        else:
            if args.distilled_ckpt_path:
                if args.teacher_nf_experiment_dir or args.teacher_photon_experiment_dir or args.teacher_binning_experiment_dir:
                    print("[Warn] distilled_ckpt_path provided; teacher experiment dirs will be ignored.")
                if args.output_teacher_components:
                    print("[Warn] --output_teacher_components requires teacher mode; ignoring because --distilled_ckpt_path is set.")
            else:
                if not args.teacher_nf_experiment_dir:
                    parser.error("--teacher_nf_experiment_dir is required when --distilled_ckpt_path is not provided.")
                has_photon = bool(args.teacher_photon_experiment_dir)
                has_binning = bool(args.teacher_binning_experiment_dir)
                if has_photon == has_binning:
                    parser.error(
                        "Provide exactly one of --teacher_photon_experiment_dir or --teacher_binning_experiment_dir "
                        "when --distilled_ckpt_path is not provided."
                    )

    if args.camera_origin is not None:
        if len(args.camera_origin) % 3 != 0:
            parser.error("--camera_origin must have a multiple of 3 values")
        args.camera_origin = [
            args.camera_origin[i:i + 3] for i in range(0, len(args.camera_origin), 3)
        ]
    if args.n_views is not None and int(args.n_views) <= 0:
        parser.error("--n_views must be > 0.")
    if args.view_idx is not None:
        if args.n_views is None:
            parser.error("--view_idx requires --n_views.")
        if int(args.view_idx) < 0 or int(args.view_idx) >= int(args.n_views):
            parser.error(
                f"--view_idx must be in [0, {int(args.n_views) - 1}] when --n_views={int(args.n_views)}."
            )
    if args.first_hit_render_xy is not None:
        args.first_hit_render_xy = [int(args.first_hit_render_xy[0]), int(args.first_hit_render_xy[1])]
        if args.first_hit_render_xy[0] < 0 or args.first_hit_render_xy[1] < 0:
            parser.error("--first_hit_render_xy requires non-negative pixel coordinates.")
        if (
            args.n_views is not None
            or args.view_idx is not None
            or args.camera_origin is not None
            or args.camera_target is not None
            or args.camera_up is not None
            or args.camera_origin_translate is not None
            or args.camera_target_translate is not None
            or args.camera_up_translate is not None
        ):
            parser.error(
                "--first_hit_render_xy cannot be combined with --n_views/--view_idx/"
                "--camera_origin/--camera_target/--camera_up/"
                "--camera_origin_translate/--camera_target_translate/--camera_up_translate."
            )
    return batch_spp, max_load, n_crops_per_batch




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render scene with learned luminaire emitter (CustomPath integrator)."
    )
    parser.add_argument("--emitter_name", type=str, default="learned_network")
    parser.add_argument("--emitter_path", type=str, required=False, default=None)
    parser.add_argument(
        "--sphere_shell_mode",
        action="store_true",
        help=(
            "Use a transformed unit sphere as runtime emitter geometry instead of loading --emitter_path. "
            "--emitter_path remains optional in this mode, except when --connector_path needs emitter XML metadata."
        ),
    )
    parser.add_argument(
        "--geometry_cull",
        action="store_true",
        help=(
            "Torch/NCL first-pass mode for --sphere_shell_mode: load --emitter_path as the visible runtime emitter "
            "geometry, but remap primary direct appearance queries onto the enclosing sphere shell."
        ),
    )
    parser.add_argument(
        "--connector_path",
        type=str,
        required=False,
        default=None,
        help="Optional non-emissive Mitsuba XML connector to place above the luminaire.",
    )
    parser.add_argument(
        "--connector_placement_mode",
        type=str,
        choices=["align_bbox_center", "preserve_local_pose"],
        default="preserve_local_pose",
        help=(
            "How to place --connector_path after applying the luminaire basis transform. "
            "'align_bbox_center' recenters the connector above the emitter bbox. "
            "'preserve_local_pose' keeps the connector exactly where its authored local coordinates place it."
        ),
    )
    parser.add_argument("--scene_path", type=str, required=False, default=None)
    parser.add_argument(
        "--strip_scene_emitters",
        action="store_true",
        help=(
            "Remove emitters from --scene_path so only the injected learned emitter contributes light. "
            "Default: keep scene emitters."
        ),
    )
    parser.add_argument(
        "--keep_scene_emitters",
        dest="strip_scene_emitters",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--distilled_ckpt_path", type=str, default="")
    parser.add_argument(
        "--importance_sampling_mode",
        type=str,
        choices=["auto", "learned", "uniform_area", "uniform_hem", "uniform_sphcap"],
        default="auto",
        help=(
            "Proposal mode for custom-emitter NEE. "
            "'auto' keeps current behavior: learned when --importance_sampling_ckpt_path is set, "
            "otherwise uniform_area."
        ),
    )
    parser.add_argument(
        "--importance_sampling_ckpt_path",
        type=str,
        default="",
        help="Optional checkpoint for learned directional importance sampling proposal.",
    )
    parser.add_argument(
        "--importance_sampling_ckpt_state",
        type=str,
        choices=["auto", "model", "raw", "ema"],
        default="auto",
        help=(
            "State dict to load from an importance-sampling checkpoint. "
            "'auto' uses model_state_dict when present, otherwise follows checkpoint metadata and falls back to raw/EMA copies."
        ),
    )
    parser.add_argument(
        "--importance_sampling_rgb_estimator",
        type=str,
        choices=[
            "unbiased",
            "biased",
            "biased_bsdf_weighted",
            "biased_luminance",
            "biased_luminance_cosweighted",
            "biased_oneMCch",
            "biased_oneMCch_lum",
        ],
        default="unbiased",
        help=(
            "Radiance estimator used when the learned discrete importance-sampling checkpoint predicts RGB. "
            "'unbiased' keeps the current surface-hit distilled-teacher path; "
            "'biased' uses the checkpoint's own per-cell RGB surrogate; "
            "'biased_bsdf_weighted' additionally weights the biased proposal by bsdf.eval at cell centers; "
            "'biased_luminance' uses the biased proposal and evaluates per-cell luminance as grayscale; "
            "'biased_luminance_cosweighted' additionally weights the luminance proposal by the local outgoing cosine; "
            "'biased_oneMCch' uniformly picks one RGB channel per sample, samples/PDFs from that channel, "
            "and returns a one-hot 3x radiance estimate; "
            "'biased_oneMCch_lum' picks one RGB channel with Rec.709 luminance weights and rescales by inverse "
            "channel probability."
        ),
    )
    parser.add_argument(
        "--biased_grid_lookup_mode",
        type=str,
        choices=["piecewise", "bilinear"],
        default="piecewise",
        help=(
            "Lookup/sampling mode for the biased RGB-discrete IS grid. "
            "'piecewise' (default): per-cell histogram (CDF inversion to sample, integer-cell PDF). "
            "'bilinear': exact-bilinear sampling and matching bilinear PDF/RGB lookup. "
            "Only meaningful when --importance_sampling_rgb_estimator is one of the 'biased*' options."
        ),
    )
    parser.add_argument(
        "--biased_bsdf_eval_mode",
        type=str,
        choices=["biased", "distilled"],
        default="distilled",
        help=(
            "Radiance evaluation for indirect BSDF paths that hit the custom emitter while using a biased RGB "
            "estimator. 'distilled' (default) uses the standard distilled appearance at the actual emitter hit; "
            "this preserves reflected appearance but intentionally makes the two MIS strategies estimate different "
            "radiance functions. 'biased' uses the checkpoint's cell RGB so NEE and BSDF sampling estimate the same "
            "surrogate integrand. Only meaningful with a biased RGB estimator."
        ),
    )
    parser.add_argument(
        "--nee_contribution_clamp",
        type=float,
        default=0.0,
        help=(
            "Biasing diagnostic knob: clamp the emitter-sampled NEE contribution before it is "
            "added to the path throughput. Disabled when <= 0."
        ),
    )
    parser.add_argument(
        "--debug_mode",
        type=str,
        choices=["none", "nee-only"],
        default="none",
        help=(
            "Integrator debug mode. 'nee-only' renders first-bounce next-event estimation only and "
            "stops before the BSDF continuation ray is intersected."
        ),
    )
    parser.add_argument(
        "--teacher_nf_experiment_dir",
        type=str,
        default="",
        help="Directional NF experiment directory (must contain config.yaml and ckpts/).",
    )
    parser.add_argument(
        "--teacher_photon_experiment_dir",
        type=str,
        default="",
        help="Photon-map experiment directory (uses latest photon_maps/photon_map_epoch*.npz).",
    )
    parser.add_argument(
        "--teacher_binning_experiment_dir",
        type=str,
        default="",
        help="Binning experiment directory (uses latest ckpts/binning_px_epoch*.npz).",
    )
    parser.add_argument(
        "--teacher_eval_tile_size",
        type=int,
        default=2**18,
        help="Tile size for teacher NF log_prob evaluation.",
    )
    parser.add_argument(
        "--max_batch",
        type=int,
        default=None,
        help="Override integrator neural evaluation batch size (default: auto from --max_load).",
    )
    parser.add_argument(
        "--is_max_batch",
        type=int,
        default=None,
        help="Override importance-sampling neural tile size (default: fallback to --max_batch).",
    )
    parser.add_argument(
        "--max_load",
        type=int,
        default=None,
        help="Primary render-load budget used to split image crops (default derived from mode).",
    )
    parser.add_argument(
        "--n_crops_per_batch",
        type=int,
        default=None,
        help=(
            "Number of image crops per SPP batch. Default: use batch_spp, i.e. roughly one spp per crop."
        ),
    )
    parser.add_argument(
        "--batch_spp",
        type=int,
        default=None,
        help="Samples per pixel per render batch (default: min(64, spp), GT: min(4096, spp)).",
    )
    parser.add_argument(
        "--enable_query_stats",
        action="store_true",
        help="Enable detailed student/importance-sampling query stats collection.",
    )
    parser.add_argument(
        "--drjit_debug",
        action="store_true",
        help="Enable Dr.Jit debug mode (extra validation and diagnostics, slower).",
    )
    parser.add_argument(
        "--drjit_symbolic_calls",
        choices=["auto", "on", "off"],
        default="auto",
        help=(
            "Control Dr.Jit symbolic virtual calls for the Dr.Jit mesh integrator. "
            "Use 'off' to test whether crop-dependent vcall specialization is causing "
            "many unique OptiX kernel builds."
        ),
    )
    parser.add_argument(
        "--teacher_hemisphere_tcnn_config_path",
        type=str,
        default="",
        help="Optional override path for the dual-disk p(hem) TCNN config.",
    )
    parser.add_argument("--photon_knn_k", type=int, default=None)
    parser.add_argument("--photon_knn_search_k", type=int, default=None)
    parser.add_argument("--photon_use_hemisphere_filter", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=None)
    parser.add_argument("--photon_two_sided_emitters", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=None)
    parser.add_argument("--photon_allow_k_eff", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=None)
    parser.add_argument("--photon_kdtree_workers", type=int, default=None)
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
        "--output_teacher_components",
        action="store_true",
        help="When using teacher rendering, also save component-only passes: p(x), p(omega|x), p(omega|x)/Kdir, and 1/cos.",
    )
    parser.add_argument("--tcnn_config_path", type=str, default="")
    parser.add_argument("--drjit_config_path", type=str, default="")
    parser.add_argument(
        "--student_arch",
        type=str,
        choices=["auto", "tcnn", "torch_distill", "drjit", "ncl_appearance", "paper_mlp"],
        default="auto",
        help="Distilled student architecture. 'auto' resolves from checkpoint metadata.",
    )
    parser.add_argument(
        "--normal_conditioning_mode",
        type=str,
        choices=["use", "constant"],
        default=None,
        help="Override normal conditioning mode for normal-aware torch_distill checkpoints.",
    )
    parser.add_argument(
        "--tcnn_input_mode",
        type=str,
        choices=["auto", "uv2", "xyz3"],
        default="auto",
        help="TCNN input layout override. 'auto' resolves from checkpoint/config input dimensionality.",
    )
    parser.add_argument(
        "--tcnn_input_dim",
        type=int,
        default=None,
        help="Optional TCNN input dimension override (e.g. 7 or 9).",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default=None,
        help="torch_distill encoding override (e.g. hashgrid, sin, hashpos_sindir, densegrid_7d_oneblob, appearance_9d).",
    )
    parser.add_argument("--n_levels", type=int, default=None)
    parser.add_argument("--n_features", type=int, default=None)
    parser.add_argument("--pos_octaves", type=int, default=None)
    parser.add_argument("--dir_octaves", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=None)
    parser.add_argument("--coords_dir", type=str, default=None)
    parser.add_argument("--dir_space", type=str, choices=["world", "local", "auto"], default="auto")
    parser.add_argument(
        "--dir_frame_mode",
        type=str,
        default="auto",
        help="Local direction frame when --dir_space=local. Use 'mesh_normal' (surface frame) or 'shell'.",
    )
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--spp", type=int, default=1024)
    parser.add_argument(
        "--n_runs",
        type=int,
        default=1,
        help="Render the same setup multiple times using seeds seed, seed+1, ..., seed+n_runs-1.",
    )
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help=(
            "Run one hidden warmup batch before the real render using the same batch_spp "
            "and crop schedule. Useful for Dr.Jit/Mitsuba kernel compilation warmup."
        ),
    )
    parser.add_argument(
        "--save_intermediate_spp",
        action="store_true",
        help="Save intermediate renders to an outputs/intermediate folder.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_depth", type=int, default=-1)
    parser.add_argument("--rr_depth", type=int, default=5)
    parser.add_argument("-H", "--height", type=int, default=None)
    parser.add_argument("-W", "--width", type=int, default=None)
    parser.add_argument("--fov", type=float, default=None)
    parser.add_argument("--fov_axis", type=str, default=None)
    parser.add_argument("--scale", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    parser.add_argument("--translate", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument(
        "--instances",
        type=str,
        default=None,
        help=(
            "JSON list of per-instance luminaire transforms, e.g. "
            "'[{\"translate\":[0,1.5,0],\"scale\":[1,1,1]},{\"translate\":[2,1.5,0],\"scale\":[1,1,1]}]'. "
            "All instances share --emitter_path / --distilled_ckpt_path / weights. "
            "When omitted, falls back to a single instance built from --translate / --scale."
        ),
    )
    parser.add_argument(
        "--instances_path",
        type=str,
        default=None,
        help="Path to a JSON file with the same schema as --instances.",
    )
    parser.add_argument("--radiance_scale", type=float, default=1.0)
    parser.add_argument(
        "--apply_radius_compensation",
        action="store_true",
        help="Scale learned radiance by base_radius/current_radius (default: disabled).",
    )
    parser.add_argument("--emitter_only", action="store_true", help="Render only the emitter (no scene geometry).")
    parser.add_argument(
        "--normalize_mode",
        type=str,
        default="sphere_vertices",
        choices=["bbox_max_extent", "sphere_vertices", "none"],
    )
    parser.add_argument(
        "--translate_absolute",
        action="store_true",
        help=(
            "Treat --translate as absolute world-space coords. Default behavior adds the scene "
            "bbox center, which makes the luminaire position depend on every other shape in the "
            "scene XML (adding/removing geometry shifts it)."
        ),
    )
    parser.add_argument("--max_distance", type=float, default=15.0)
    parser.add_argument("--camera_origin", type=float, nargs="+", required=False)
    parser.add_argument("--camera_target", type=float, nargs=3, required=False)
    parser.add_argument("--camera_up", type=float, nargs=3, required=False)
    parser.add_argument(
        "--camera_origin_translate",
        type=float,
        nargs=3,
        default=None,
        help="Add this offset to the resolved camera origin (scene camera, explicit origin, or generated views).",
    )
    parser.add_argument(
        "--camera_target_translate",
        type=float,
        nargs=3,
        default=None,
        help="Add this offset to the resolved camera target (scene camera, explicit target, or auto target).",
    )
    parser.add_argument(
        "--camera_up_translate",
        type=float,
        nargs=3,
        default=None,
        help="Add this offset to the resolved camera up vector before rebuilding the sensor transform.",
    )
    parser.add_argument("--n_views", type=int, required=False)
    parser.add_argument(
        "--view_idx",
        type=int,
        default=None,
        help="Zero-based index of a single camera view to render out of --n_views.",
    )
    parser.add_argument("--camera_radius", type=float, default=None)
    parser.add_argument(
        "--first_hit_render_xy",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help=(
            "Absolute top-left pixel coordinates in saved EXR image space. "
            "Trace this pixel once to find a first-hit anchor, "
            "then render from that point using the scene sensor projection."
        ),
    )
    parser.add_argument(
        "--first_hit_query_width",
        type=int,
        default=None,
        help=(
            "Film width used only to interpret --first_hit_render_xy. "
            "Use this to pick the anchor in one resolution while rendering the first-hit view at --width."
        ),
    )
    parser.add_argument(
        "--first_hit_query_height",
        type=int,
        default=None,
        help=(
            "Film height used only to interpret --first_hit_render_xy. "
            "Use this to pick the anchor in one resolution while rendering the first-hit view at --height."
        ),
    )
    parser.add_argument("--render_gt", action="store_true", help="Render ground truth if available.")
    parser.add_argument("--gt_scene_path", type=str, default="", help="Path to ground truth scene XML.")
    return parser


def run_cli(*, integrator_type: str = "mypath", integrator_profile: str = "default") -> None:
    parser = build_parser()
    args = parser.parse_args()
    resolved_integrator_type, resolved_integrator_profile = _resolve_integrator_selection(
        args,
        integrator_type=integrator_type,
        integrator_profile=integrator_profile,
    )
    if integrator_type == "auto" and integrator_profile == "auto":
        print(
            "[Integrator] auto-selected type={itype} profile={profile} from student_arch={arch}".format(
                itype=resolved_integrator_type,
                profile=resolved_integrator_profile,
                arch=_read_checkpoint_student_arch(args.distilled_ckpt_path)
                if getattr(args, "distilled_ckpt_path", "")
                else str(getattr(args, "student_arch", "auto")),
            )
        )
    batch_spp, max_load, n_crops_per_batch = _postprocess_and_validate_args(
        args,
        parser,
        integrator_profile=resolved_integrator_profile,
    )
    main(
        args,
        integrator_type=resolved_integrator_type,
        batch_spp=batch_spp,
        max_load=max_load,
        n_crops_per_batch=n_crops_per_batch,
    )
