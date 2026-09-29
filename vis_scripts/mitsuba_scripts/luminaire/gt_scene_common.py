from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import drjit as dr
import mitsuba as mi
import numpy as np

from utils.mitsuba_scene_utils import (
    bounding_sphere_from_vertices,
    load_mitsuba_scene_with_integrator_fallback,
    save_exr,
)
from utils.convert_mitsuba_xml import _prepare_legacy_ply_meshes_for_v3
from vis_scripts.mitsuba_scripts.render_utils import (
    compute_emitter_max_distance_ratio,
    fibonacci_sphere,
    xml_to_dict,
)

from .xml_export import prepare_scene_dict_for_mitsuba_dict_load

SPHERE_RADIUS_SHELL_MULTIPLIER = 1.0 + 1e-3

_SENSOR_TYPES = {"perspective", "thinlens", "orthographic", "spherical", "telecentric"}
_EMITTER_TYPES = {
    "area",
    "point",
    "spot",
    "directional",
    "constant",
    "envmap",
    "sunsky",
    "sun",
    "sky",
    "projector",
}


def _mi_ready_scene_dict(scene_dict: dict[str, Any]) -> dict[str, Any]:
    ready_scene_dict = prepare_scene_dict_for_mitsuba_dict_load(scene_dict)
    _prepare_legacy_ply_meshes_for_v3(
        ready_scene_dict,
        export_dir=Path.home() / ".cache" / "flow_matching" / "mitsuba_v3_meshes",
    )
    return ready_scene_dict


def prepare_scene_dict_for_runtime_load(scene_dict: dict[str, Any]) -> dict[str, Any]:
    return _mi_ready_scene_dict(scene_dict)


def arg_was_provided(flag_short: str, flag_long: str) -> bool:
    for arg in sys.argv[1:]:
        if arg == flag_short or arg == flag_long:
            return True
        if arg.startswith(f"{flag_short}=") or arg.startswith(f"{flag_long}="):
            return True
        if arg.startswith(flag_short) and arg != flag_short:
            return True
    return False


def sanitize_prefix(name: str) -> str:
    if not name:
        return "luminaire_"
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(name))
    if not safe.endswith("_"):
        safe += "_"
    return safe


def update_ids_recursive(obj: Any, id_map: dict[str, str]) -> None:
    if isinstance(obj, dict):
        obj_id = obj.get("id")
        if obj_id in id_map:
            obj["id"] = id_map[obj_id]
        if obj.get("type") == "ref" and obj.get("id") in id_map:
            obj["id"] = id_map[obj["id"]]
        for key, value in obj.items():
            if str(key).startswith("__"):
                continue
            update_ids_recursive(value, id_map)
    elif isinstance(obj, list):
        for item in obj:
            update_ids_recursive(item, id_map)


def collect_defined_ids(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        obj_id = obj.get("id")
        if obj_id and obj.get("type") != "ref":
            out.add(str(obj_id))
        for key, value in obj.items():
            if str(key).startswith("__"):
                continue
            collect_defined_ids(value, out)
    elif isinstance(obj, list):
        for item in obj:
            collect_defined_ids(item, out)


def _build_id_map(ids: set[str], prefix: str, existing_ids: set[str]) -> dict[str, str]:
    id_map: dict[str, str] = {}
    used_ids = set(existing_ids)
    for obj_id in sorted(ids):
        base_id = f"{prefix}{obj_id}"
        new_id = base_id
        suffix = 1
        while new_id in used_ids:
            new_id = f"{base_id}_{suffix}"
            suffix += 1
        id_map[obj_id] = new_id
        used_ids.add(new_id)
    return id_map


def _dedupe_defined_ids_in_place(obj: Any, used_ids: set[str]) -> None:
    if isinstance(obj, dict):
        obj_id = obj.get("id")
        if obj_id and obj.get("type") != "ref":
            obj_id = str(obj_id)
            if obj_id in used_ids:
                suffix = 1
                new_id = f"{obj_id}_{suffix}"
                while new_id in used_ids:
                    suffix += 1
                    new_id = f"{obj_id}_{suffix}"
                obj["id"] = new_id
                used_ids.add(new_id)
            else:
                used_ids.add(obj_id)
        for key, value in obj.items():
            if str(key).startswith("__"):
                continue
            _dedupe_defined_ids_in_place(value, used_ids)
    elif isinstance(obj, list):
        for item in obj:
            _dedupe_defined_ids_in_place(item, used_ids)


def prefix_scene_dict(scene_dict: dict[str, Any], prefix: str, existing_ids: set[str]) -> dict[str, Any]:
    defined_ids = {str(key) for key in scene_dict.keys() if not str(key).startswith("__")}
    collect_defined_ids(scene_dict, defined_ids)
    id_map = _build_id_map(defined_ids, prefix, existing_ids)
    remapped: dict[str, Any] = {}
    for key, value in scene_dict.items():
        if str(key).startswith("__"):
            remapped[key] = value
            continue
        remapped[id_map.get(str(key), str(key))] = value
    for value in remapped.values():
        update_ids_recursive(value, id_map)
    used_ids = set(existing_ids)
    _dedupe_defined_ids_in_place(remapped, used_ids)
    return remapped


def top_level_defined_ids(scene_dict: dict[str, Any]) -> set[str]:
    ids = {str(key) for key in scene_dict.keys() if not str(key).startswith("__")}
    for value in scene_dict.values():
        if isinstance(value, dict):
            obj_id = value.get("id")
            if obj_id and value.get("type") != "ref":
                ids.add(str(obj_id))
    return ids


def replace_inline_defs_with_refs(container: Any, top_level_ids: set[str]) -> None:
    if isinstance(container, dict):
        for key in list(container.keys()):
            if str(key).startswith("__"):
                continue
            value = container[key]
            if isinstance(value, dict):
                obj_id = value.get("id")
                if obj_id in top_level_ids and key not in top_level_ids and value.get("type") != "ref":
                    container[key] = {"type": "ref", "id": obj_id}
                    continue
            replace_inline_defs_with_refs(value, top_level_ids)
    elif isinstance(container, list):
        for item in container:
            replace_inline_defs_with_refs(item, top_level_ids)


def _copy_scene_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _copy_scene_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_scene_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_scene_tree(item) for item in value)
    return value


def scale_emitter_radiance(obj: Any, scale: float, parent_key: str | None = None) -> None:
    if scale == 1.0:
        return
    if isinstance(obj, dict):
        is_emitter = parent_key == "emitter" or obj.get("type") in _EMITTER_TYPES
        for key, value in obj.items():
            if str(key).startswith("__"):
                continue
            if is_emitter:
                if isinstance(value, dict) and value.get("type") in {"rgb", "srgb"} and "value" in value:
                    value["value"] = [float(v) * scale for v in value["value"]]
                elif key in {"radiance", "intensity", "power", "scale"} and isinstance(value, (int, float)):
                    obj[key] = float(value) * scale
            scale_emitter_radiance(value, scale, str(key))
    elif isinstance(obj, list):
        for item in obj:
            scale_emitter_radiance(item, scale, parent_key)


def _find_existing_key(container: dict[str, Any], candidates: tuple[str, ...], default: str | None = None) -> str | None:
    for key in candidates:
        if key in container:
            return key
    return default


def find_sensor_keys(scene_dict: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for key, value in scene_dict.items():
        if str(key).startswith("__") or not isinstance(value, dict):
            continue
        if key == "sensor":
            keys.append(str(key))
            continue
        if "film" in value and "sampler" in value:
            keys.append(str(key))
            continue
        if value.get("type") in _SENSOR_TYPES:
            keys.append(str(key))
    return keys


def update_sensor_film(sensor_dict: dict[str, Any], width: int | None, height: int | None) -> None:
    film = sensor_dict.get("film")
    if not isinstance(film, dict):
        return
    if width is not None:
        film["width"] = int(width)
    if height is not None:
        film["height"] = int(height)


def _get_sensor_sampler(sensor_dict: dict[str, Any]) -> dict[str, Any] | None:
    sampler = sensor_dict.get("sampler")
    return sampler if isinstance(sampler, dict) else None


def _get_sensor_to_world_key(sensor_dict: dict[str, Any]) -> str:
    return _find_existing_key(sensor_dict, ("to_world", "toWorld"), default="to_world") or "to_world"


def _extract_sensor_origin(sensor_dict: dict[str, Any]) -> list[float]:
    key = _get_sensor_to_world_key(sensor_dict)
    transform = sensor_dict.get(key)
    if transform is None:
        raise ValueError("Sensor has no to_world transform; cannot infer existing camera origin.")
    matrix_attr = getattr(transform, "matrix", None)
    if matrix_attr is None:
        raise ValueError(f"Sensor to_world value of type {type(transform)!r} has no matrix attribute.")
    mat = np.array(matrix_attr, dtype=np.float32)
    if mat.shape != (4, 4):
        raise ValueError(f"Sensor to_world matrix has unexpected shape {mat.shape}, expected (4, 4).")
    return [float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])]


def _normalize_vec3(vec: np.ndarray, *, default: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return np.asarray(default, dtype=np.float32)
    return arr / norm


def _extract_scene_camera_pose(
    scene_dict: dict[str, Any],
    sensor_key: str,
) -> tuple[list[float], list[float], list[float]]:
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError(f"Sensor '{sensor_key}' is missing or invalid.")

    to_world = sensor.get(_get_sensor_to_world_key(sensor))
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


def _get_fov_axis_key(sensor_dict: dict[str, Any]) -> str:
    return _find_existing_key(sensor_dict, ("fov_axis", "fovAxis"), default="fov_axis") or "fov_axis"


def _default_sensor_scene_dict(width: int | None, height: int | None) -> dict[str, Any]:
    cbox = mi.cornell_box()
    sensor = cbox.get("sensor")
    if not isinstance(sensor, dict):
        raise ValueError("Failed to build default sensor for emitter-only render.")
    update_sensor_film(sensor, width, height)
    return {"sensor": sensor}


def _load_scene_xml_dict(scene_path: str) -> dict[str, Any]:
    return xml_to_dict(
        scene_path,
        normalize_mode="none",
        include_xml_metadata=True,
    )


def _load_scene_dict_and_center(args: argparse.Namespace) -> tuple[dict[str, Any], list[float] | None, mi.Scene | None]:
    if args.emitter_only:
        if args.scene_path:
            if args.first_hit_render_xy is not None:
                print(
                    "Emitter-only render: --scene_path is used only for --first_hit_render_xy "
                    "intersection query."
                )
            else:
                print("Warning: --emitter_only ignores --scene_path; rendering only the emitter.")
        return _default_sensor_scene_dict(getattr(args, "width", None), getattr(args, "height", None)), None, None

    if args.scene_path:
        scene_dict = _load_scene_xml_dict(args.scene_path)
        scene_for_ratio = mi.load_dict(_mi_ready_scene_dict(scene_dict))
    else:
        print("No --scene_path provided; using the Cornell box.")
        scene_dict = mi.cornell_box()
        if getattr(args, "width", None) is not None:
            scene_dict["sensor"]["film"]["width"] = int(args.width)
        if getattr(args, "height", None) is not None:
            scene_dict["sensor"]["film"]["height"] = int(args.height)
        for key in ("small-box", "large-box", "light"):
            if key in scene_dict:
                del scene_dict[key]
        scene_dict["blocker"] = {
            "type": "cube",
            "to_world": mi.ScalarAffineTransform4f.translate([0, -0.8, 0])
            @ mi.ScalarAffineTransform4f.scale([0.25, 0.01, 0.25])
            @ mi.ScalarAffineTransform4f.rotate([1, 0, 0], 270),
        }
        scene_for_ratio = mi.load_dict(scene_dict)

    scene_bbox = scene_for_ratio.bbox()
    scene_center = [
        float(scene_bbox.center().x),
        float(scene_bbox.center().y),
        float(scene_bbox.center().z),
    ]
    return scene_dict, scene_center, scene_for_ratio


def _load_scene_dict_for_first_hit_query(args: argparse.Namespace) -> dict[str, Any]:
    if args.scene_path:
        return _load_scene_xml_dict(args.scene_path)

    print("No --scene_path provided; using the Cornell box for first-hit query.")
    scene_dict = mi.cornell_box()
    if getattr(args, "width", None) is not None:
        scene_dict["sensor"]["film"]["width"] = int(args.width)
    if getattr(args, "height", None) is not None:
        scene_dict["sensor"]["film"]["height"] = int(args.height)
    for key in ("small-box", "large-box", "light"):
        if key in scene_dict:
            del scene_dict[key]
    return scene_dict


def _infer_luminaire_anchor_from_scene_xml(scene_path: str | None) -> list[float] | None:
    if not scene_path:
        return None
    try:
        text = Path(scene_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    marker = "<!-- luminaires -->"
    marker_idx = text.find(marker)
    if marker_idx >= 0:
        text = text[marker_idx:]

    transform_pattern = re.compile(
        r"<transform\b[^>]*name\s*=\s*\"(?:toWorld|to_world)\"[^>]*>(.*?)</transform>",
        re.IGNORECASE | re.DOTALL,
    )
    translate_pattern = re.compile(r"<translate\b([^>]*)/>", re.IGNORECASE | re.DOTALL)
    attr_pattern = re.compile(r"\b([xyz])\s*=\s*\"([^\"]+)\"", re.IGNORECASE)

    for transform_match in transform_pattern.finditer(text):
        body = transform_match.group(1)
        translate_match = translate_pattern.search(body)
        if translate_match is None:
            continue
        coords = {"x": 0.0, "y": 0.0, "z": 0.0}
        found_any = False
        for axis, value in attr_pattern.findall(translate_match.group(1)):
            coords[axis.lower()] = float(value)
            found_any = True
        if found_any:
            return [coords["x"], coords["y"], coords["z"]]
    return None


def _resolve_emitter_translate(
    scene_center: list[float] | None,
    translate: list[float],
    *,
    scene_anchor: list[float] | None = None,
    translate_absolute: bool = False,
) -> list[float]:
    offset = [float(translate[0]), float(translate[1]), float(translate[2])]
    if translate_absolute:
        return offset
    base = scene_anchor if scene_anchor is not None else scene_center
    if base is None:
        return offset
    return [base[0] + offset[0], base[1] + offset[1], base[2] + offset[2]]


def _parse_instances_arg(args: argparse.Namespace) -> list[dict[str, list[float]]]:
    """Parse --instances_path into a normalized list of {translate, scale} dicts.

    Falls back to a single instance built from --translate/--scale when
    no per-instance JSON is provided.
    """
    raw = None
    if getattr(args, "instances_path", None):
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
        raise ValueError(
            "Failed to parse --instances_path JSON. Expected a non-empty list like "
            "[{\"translate\": [0, 1.5, 0], \"scale\": [1, 1, 1]}]."
        ) from exc
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise ValueError("--instances_path must contain a non-empty JSON list.")
    out: list[dict[str, list[float]]] = []
    for i, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise ValueError(f"--instances_path[{i}] must be an object with 'translate' and 'scale'.")
        translate = [float(v) for v in entry.get("translate", [0.0, 0.0, 0.0])]
        scale = [float(v) for v in entry.get("scale", [1.0, 1.0, 1.0])]
        if len(translate) != 3 or len(scale) != 3:
            raise ValueError(
                f"--instances_path[{i}] translate/scale must each have 3 floats; "
                f"got translate={translate}, scale={scale}."
            )
        out.append({"translate": translate, "scale": scale})
    return out


def _load_emitter_scene_dict(args: argparse.Namespace, emitter_translate: list[float]) -> dict[str, Any]:
    to_world_transform = (
        mi.ScalarAffineTransform4f.translate(emitter_translate)
        @ mi.ScalarAffineTransform4f.scale(args.scale)
    )
    emitter_scene_dict = xml_to_dict(
        args.emitter_path,
        to_world_transform,
        1.0,
        normalize_mode=args.normalize_mode,
        include_xml_metadata=True,
    )
    scale_emitter_radiance(emitter_scene_dict, float(args.radiance_scale))
    keys_to_remove = []
    for key, value in emitter_scene_dict.items():
        if str(key).startswith("__"):
            continue
        if key in {"sensor", "integrator"}:
            keys_to_remove.append(key)
            continue
        if isinstance(value, dict) and value.get("type") in _SENSOR_TYPES.union({"path"}):
            keys_to_remove.append(key)
    for key in keys_to_remove:
        emitter_scene_dict.pop(key, None)
    return emitter_scene_dict


def _luminaire_basis_world_transform(
    xml_file: str,
    *,
    normalize_mode: str,
    scale: list[float],
    translate: list[float],
) -> mi.ScalarAffineTransform4f:
    center_base, radius_base = bounding_sphere_from_vertices(xml_file)
    center_base = np.asarray(center_base, dtype=np.float32).reshape(3)
    radius_base = float(radius_base)
    if radius_base <= 0.0:
        raise ValueError(f"Invalid bounding sphere radius for xml_file={xml_file}")

    norm_scale = 1.0
    norm_translate = np.zeros(3, dtype=np.float32)
    if normalize_mode == "sphere_vertices":
        norm_scale = 1.0 / radius_base
        norm_translate = -center_base
    elif normalize_mode == "bbox_max_extent":
        scene = load_mitsuba_scene_with_integrator_fallback(xml_file)
        bbox = scene.bbox()
        extents = bbox.extents()
        max_extent = max(float(extents.x), float(extents.y), float(extents.z))
        if max_extent <= 0.0:
            raise ValueError(f"Invalid bbox extent for xml_file={xml_file}")
        norm_scale = 2.0 / max_extent
        norm_translate = -np.array(
            [float(bbox.center().x), float(bbox.center().y), float(bbox.center().z)],
            dtype=np.float32,
        )
    elif normalize_mode != "none":
        raise ValueError(f"Unsupported normalize_mode '{normalize_mode}'")

    scale_vec = np.asarray(scale, dtype=np.float32).reshape(3)
    translate_vec = np.asarray(translate, dtype=np.float32).reshape(3)
    norm_transform = (
        mi.ScalarAffineTransform4f.scale(float(norm_scale))
        @ mi.ScalarAffineTransform4f.translate(norm_translate.tolist())
    )
    ext_transform = (
        mi.ScalarAffineTransform4f.translate(translate_vec.tolist())
        @ mi.ScalarAffineTransform4f.scale(scale_vec.tolist())
    )
    return ext_transform @ norm_transform


def _bbox_to_dict(bbox: mi.ScalarBoundingBox3f) -> dict[str, list[float]]:
    min_pt = [float(bbox.min.x), float(bbox.min.y), float(bbox.min.z)]
    max_pt = [float(bbox.max.x), float(bbox.max.y), float(bbox.max.z)]
    center = [float(bbox.center().x), float(bbox.center().y), float(bbox.center().z)]
    return {"min": min_pt, "max": max_pt, "center": center}


def _scene_dict_bbox(scene_dict: dict[str, Any], *, label: str) -> mi.ScalarBoundingBox3f:
    scene = mi.load_dict(_mi_ready_scene_dict(scene_dict))
    bbox = scene.bbox()
    if not np.all(
        np.isfinite(
            np.asarray(
                [
                    float(bbox.min.x),
                    float(bbox.min.y),
                    float(bbox.min.z),
                    float(bbox.max.x),
                    float(bbox.max.y),
                    float(bbox.max.z),
                ],
                dtype=np.float32,
            )
        )
    ):
        raise ValueError(f"Invalid bbox for {label}.")
    return bbox


def _apply_world_transform_to_shapes(obj: Any, transform: mi.ScalarAffineTransform4f) -> None:
    if isinstance(obj, dict):
        if obj.get("__xml_tag__") == "shape" or obj.get("type") in {"sphere", "cube", "rectangle", "disk", "obj", "ply", "serialized", "instance", "shapegroup"}:
            current = obj.get("to_world")
            obj["to_world"] = transform @ (current if current is not None else mi.ScalarAffineTransform4f())
            return
        for key, value in obj.items():
            if str(key).startswith("__"):
                continue
            _apply_world_transform_to_shapes(value, transform)
    elif isinstance(obj, list):
        for item in obj:
            _apply_world_transform_to_shapes(item, transform)


def _remove_scene_controls(scene_dict: dict[str, Any]) -> None:
    keys_to_remove = []
    for key, value in scene_dict.items():
        if str(key).startswith("__"):
            continue
        if key in {"sensor", "integrator"}:
            keys_to_remove.append(key)
            continue
        if isinstance(value, dict) and value.get("__xml_tag__") in {"sensor", "integrator"}:
            keys_to_remove.append(key)
            continue
        if isinstance(value, dict) and value.get("type") in _SENSOR_TYPES.union({"path"}):
            keys_to_remove.append(key)
    for key in keys_to_remove:
        scene_dict.pop(key, None)


def _load_connector_scene_dict(
    args: argparse.Namespace,
    *,
    emitter_scene_dict: dict[str, Any],
    emitter_translate: list[float],
) -> dict[str, Any] | None:
    connector_path = getattr(args, "connector_path", None)
    if not connector_path:
        return None

    basis_transform = _luminaire_basis_world_transform(
        args.emitter_path,
        normalize_mode=args.normalize_mode,
        scale=args.scale,
        translate=emitter_translate,
    )
    connector_scene_dict = xml_to_dict(
        connector_path,
        basis_transform,
        1.0,
        normalize_mode="none",
        include_xml_metadata=True,
    )
    _remove_scene_controls(connector_scene_dict)

    emitter_bbox = _scene_dict_bbox(emitter_scene_dict, label="luminaire connector anchor")
    connector_bbox = _scene_dict_bbox(connector_scene_dict, label="connector")
    emitter_center = np.asarray(
        [float(emitter_bbox.center().x), float(emitter_bbox.center().y), float(emitter_bbox.center().z)],
        dtype=np.float32,
    )
    connector_center = np.asarray(
        [float(connector_bbox.center().x), float(connector_bbox.center().y), float(connector_bbox.center().z)],
        dtype=np.float32,
    )
    connector_placement_mode = str(getattr(args, "connector_placement_mode", "align_bbox_center") or "align_bbox_center")
    if connector_placement_mode == "preserve_local_pose":
        translate_delta = np.zeros(3, dtype=np.float32)
    else:
        translate_delta = np.asarray(
            [
                emitter_center[0] - connector_center[0],
                float(emitter_bbox.max.y) - float(connector_bbox.min.y),
                emitter_center[2] - connector_center[2],
            ],
            dtype=np.float32,
        )
        _apply_world_transform_to_shapes(
            connector_scene_dict,
            mi.ScalarAffineTransform4f.translate(translate_delta.tolist()),
        )
    final_bbox = _scene_dict_bbox(connector_scene_dict, label="translated connector")
    return {
        "path": str(connector_path),
        "placement_mode": connector_placement_mode,
        "scene_dict": connector_scene_dict,
        "translate_delta": translate_delta.tolist(),
        "bbox": _bbox_to_dict(final_bbox),
    }


def compute_emitter_world_sphere(
    xml_file: str,
    *,
    normalize_mode: str,
    scale: list[float],
    translate: list[float],
) -> tuple[np.ndarray, float]:
    center_base, radius_base = bounding_sphere_from_vertices(xml_file)
    center_base = np.asarray(center_base, dtype=np.float32)
    radius_base = float(radius_base)
    if radius_base <= 0.0:
        raise ValueError(f"Invalid bounding sphere radius for xml_file={xml_file}")

    norm_scale = 1.0
    norm_translate = np.zeros(3, dtype=np.float32)
    if normalize_mode == "sphere_vertices":
        norm_scale = 1.0 / radius_base
        norm_translate = -center_base
    elif normalize_mode == "bbox_max_extent":
        scene = load_mitsuba_scene_with_integrator_fallback(xml_file)
        bbox = scene.bbox()
        extents = bbox.extents()
        max_extent = max(float(extents.x), float(extents.y), float(extents.z))
        if max_extent <= 0.0:
            raise ValueError(f"Invalid bbox extent for xml_file={xml_file}")
        norm_scale = 2.0 / max_extent
        norm_translate = -np.array(
            [float(bbox.center().x), float(bbox.center().y), float(bbox.center().z)],
            dtype=np.float32,
        )
    elif normalize_mode != "none":
        raise ValueError(f"Unsupported normalize_mode '{normalize_mode}'")

    scale_vec = np.asarray(scale, dtype=np.float32).reshape(3)
    translate_vec = np.asarray(translate, dtype=np.float32).reshape(3)
    norm_transform = (
        mi.ScalarAffineTransform4f.scale(float(norm_scale))
        @ mi.ScalarAffineTransform4f.translate(norm_translate.tolist())
    )
    ext_transform = (
        mi.ScalarAffineTransform4f.translate(translate_vec.tolist())
        @ mi.ScalarAffineTransform4f.scale(scale_vec.tolist())
    )
    combined = ext_transform @ norm_transform

    mat = np.array(combined.matrix, dtype=np.float32)
    center_h = np.concatenate([center_base, np.array([1.0], dtype=np.float32)], axis=0)
    center_world = (mat @ center_h)[:3]
    linear = mat[:3, :3]
    scale_factor = float(np.max(np.linalg.norm(linear, axis=0)))
    radius_world = radius_base * scale_factor
    return center_world, radius_world


def camera_target(args: argparse.Namespace, emitter_scene_dict: dict[str, Any], scene_center: list[float] | None) -> list[float]:
    if args.normalize_mode != "none":
        if scene_center is None:
            return [float(args.translate[0]), float(args.translate[1]), float(args.translate[2])]
        return [
            float(scene_center[0]) + float(args.translate[0]),
            float(scene_center[1]) + float(args.translate[1]),
            float(scene_center[2]) + float(args.translate[2]),
        ]
    dummy_scene = mi.load_dict(_mi_ready_scene_dict(emitter_scene_dict))
    bbox = dummy_scene.bbox()
    center = bbox.center()
    return [float(center.x), float(center.y), float(center.z)]


def _compute_first_hit_anchor(
    args: argparse.Namespace,
    *,
    luminaire_center: list[float],
    flip_y: bool,
) -> dict[str, Any]:
    def _vec3_lane0_to_list(v: Any) -> list[float]:
        arr = np.array(v)
        if arr.ndim == 1:
            return [float(arr[0]), float(arr[1]), float(arr[2])]
        arr = arr.reshape(3, -1)
        return [float(arr[0, 0]), float(arr[1, 0]), float(arr[2, 0])]

    query_scene_dict = _load_scene_dict_for_first_hit_query(args)
    sensor_key, width, height = configure_sensor_scene(
        query_scene_dict,
        args,
        width_provided=getattr(args, "width", None) is not None,
        height_provided=getattr(args, "height", None) is not None,
        emitter_only_width_height_override=True,
    )
    px = int(args.first_hit_render_xy[0])
    py_input = int(args.first_hit_render_xy[1])
    if px < 0 or px >= width or py_input < 0 or py_input >= height:
        raise ValueError(
            f"--first_hit_render_xy ({px}, {py_input}) is outside film bounds [0, {width - 1}] x [0, {height - 1}]."
        )
    py = (height - 1 - py_input) if flip_y else py_input

    scene = mi.load_dict(_mi_ready_scene_dict(query_scene_dict))
    sensor = scene.sensors()[0]
    film_sample = mi.Point2f((float(px) + 0.5) / float(width), (float(py) + 0.5) / float(height))
    ray, _ = sensor.sample_ray(0.0, 0.5, film_sample, mi.Point2f(0.5, 0.5), True)
    si = scene.ray_intersect(mi.Ray3f(ray), True)
    if not bool(dr.all(si.is_valid())):
        raise ValueError(
            f"--first_hit_render_xy ({px}, {py_input}) did not hit scene geometry. "
            "Please choose a different pixel."
        )

    hit_point = _vec3_lane0_to_list(si.p)
    hit_normal = _vec3_lane0_to_list(si.n)
    target = [float(luminaire_center[0]), float(luminaire_center[1]), float(luminaire_center[2])]
    return {
        "pixel_xy_input": [px, py_input],
        "pixel_xy_internal": [px, py],
        "film_size": [int(width), int(height)],
        "first_hit_point": hit_point,
        "first_hit_normal": hit_normal,
        "first_hit_target": target,
        "source_scene": str(args.scene_path) if args.scene_path else "cornell_box",
    }


def configure_first_hit_render_sensor(
    scene_dict: dict[str, Any],
    *,
    sensor_key: str,
    first_hit_config: dict[str, Any] | None,
) -> None:
    if first_hit_config is None:
        return
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError("Invalid sensor dictionary while configuring first-hit rendering.")
    hit_point = [float(v) for v in first_hit_config["first_hit_point"]]
    hit_normal = [float(v) for v in first_hit_config["first_hit_normal"]]
    target = [float(v) for v in first_hit_config["first_hit_target"]]
    sensor[_get_sensor_to_world_key(sensor)] = mi.ScalarTransform4f.look_at(
        origin=hit_point,
        target=target,
        up=hit_normal,
    )


def configure_sensor_scene(
    scene_dict: dict[str, Any],
    args: argparse.Namespace,
    *,
    width_provided: bool,
    height_provided: bool,
    emitter_only_width_height_override: bool,
) -> tuple[str, int, int]:
    sensor_keys = find_sensor_keys(scene_dict)
    if not sensor_keys:
        raise ValueError(f"No sensor found in scene file: {getattr(args, 'scene_path', None)}")
    sensor_key = sensor_keys[0]
    sensor = scene_dict[sensor_key]
    if not isinstance(sensor, dict):
        raise ValueError("Invalid sensor dictionary.")

    if getattr(args, "emitter_only", False) and emitter_only_width_height_override:
        width_override = getattr(args, "width", None)
        height_override = getattr(args, "height", None)
    else:
        width_override = getattr(args, "width", None) if (not getattr(args, "scene_path", None) or width_provided) else None
        height_override = getattr(args, "height", None) if (not getattr(args, "scene_path", None) or height_provided) else None
    update_sensor_film(sensor, width_override, height_override)

    film = sensor.get("film", {})
    if not isinstance(film, dict):
        raise ValueError("Sensor film missing.")
    width = film.get("width", None) or width_override
    height = film.get("height", None) or height_override
    if width is None or height is None:
        raise ValueError("Film width/height missing; provide --width/--height or define them in scene_path.")
    width = int(width)
    height = int(height)

    sensor_type = sensor.get("type")
    if getattr(args, "fov", None) is not None and sensor_type in {"perspective", "thinlens"}:
        sensor["fov"] = float(args.fov)
    if getattr(args, "fov_axis", None) is not None and sensor_type in {"perspective", "thinlens"}:
        sensor[_get_fov_axis_key(sensor)] = str(args.fov_axis)
    if getattr(args, "fov", None) is None and getattr(args, "emitter_only", False) and getattr(args, "n_views", None) is not None:
        if sensor_type in {"perspective", "thinlens"}:
            sensor["fov"] = 60.0
            sensor.setdefault(_get_fov_axis_key(sensor), "y")
    return sensor_key, width, height


def apply_camera_pose(
    scene_dict: dict[str, Any],
    *,
    sensor_key: str,
    origin: list[float],
    target: list[float],
    up: list[float],
    explicit_up: bool,
) -> None:
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError("Invalid sensor dictionary.")
    rel = np.asarray(origin, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    rel_n = rel / (np.linalg.norm(rel) + 1e-12)
    if explicit_up:
        up_value = [float(v) for v in up]
    else:
        up_value = [0.0, 0.0, 1.0] if np.allclose(rel_n, [0.0, 1.0, 0.0], atol=1e-4) else [float(v) for v in up]
    sensor[_get_sensor_to_world_key(sensor)] = mi.ScalarTransform4f.look_at(
        origin=[float(v) for v in origin],
        target=[float(v) for v in target],
        up=up_value,
    )


def build_combined_gt_scene_dict(
    args: argparse.Namespace,
    *,
    width_provided: bool,
    height_provided: bool,
    flip_first_hit_y: bool,
    require_single_view: bool = False,
) -> dict[str, Any]:
    if not args.emitter_path:
        raise ValueError("--emitter_path is required to load the emitter.")

    scene_dict, scene_center, scene_for_ratio = _load_scene_dict_and_center(args)
    instances = _parse_instances_arg(args)
    n_instances = int(len(instances))
    scene_anchor = _infer_luminaire_anchor_from_scene_xml(getattr(args, "scene_path", None))
    if scene_anchor is not None:
        print(f"Using luminaire anchor from scene XML: {scene_anchor}")
    existing_ids = {str(key) for key in scene_dict.keys() if not str(key).startswith("__")}
    collect_defined_ids(scene_dict, existing_ids)
    per_instance: list[dict[str, Any]] = []

    for idx, instance in enumerate(instances):
        args_i = argparse.Namespace(**vars(args))
        args_i.translate = [float(v) for v in instance["translate"]]
        args_i.scale = [float(v) for v in instance["scale"]]
        emitter_translate_i = _resolve_emitter_translate(
            scene_center,
            args_i.translate,
            scene_anchor=scene_anchor,
            translate_absolute=bool(getattr(args, "translate_absolute", False)),
        )
        emitter_scene_dict_i = _load_emitter_scene_dict(args_i, emitter_translate_i)
        connector_info_i = _load_connector_scene_dict(
            args_i,
            emitter_scene_dict=emitter_scene_dict_i,
            emitter_translate=emitter_translate_i,
        )

        if not getattr(args, "emitter_only", False):
            ratio_i, lum_radius_world_i, _ = compute_emitter_max_distance_ratio(
                scene_for_ratio,
                args.emitter_path,
                translate=emitter_translate_i,
                scale=args_i.scale,
                normalize_mode=args.normalize_mode,
            )
            if lum_radius_world_i > 0.0:
                print(
                    f"[Instance {idx}] Luminaire radius: {lum_radius_world_i:.6f}, "
                    f"Max distance ratio: {ratio_i:.6f}x"
                )
                if ratio_i > float(args.max_distance):
                    raise ValueError(
                        f"Instance {idx} max distance ratio {ratio_i:.6f}x exceeds "
                        f"--max_distance {float(args.max_distance):.6f}."
                    )
        elif idx == 0:
            print("Emitter-only mode: skipping max-distance check against scene geometry.")

        remapped_connector_scene_i = None
        if connector_info_i is not None:
            remapped_connector_scene_i = prefix_scene_dict(
                _copy_scene_tree(connector_info_i["scene_dict"]),
                sanitize_prefix(f"{args.emitter_name}_{idx:02d}_connector"),
                existing_ids,
            )
            replace_inline_defs_with_refs(
                remapped_connector_scene_i,
                top_level_defined_ids(remapped_connector_scene_i),
            )
            for key, value in remapped_connector_scene_i.items():
                scene_dict[key] = value
            existing_ids = {str(key) for key in scene_dict.keys() if not str(key).startswith("__")}
            collect_defined_ids(scene_dict, existing_ids)

        remapped_emitter_scene_i = prefix_scene_dict(
            emitter_scene_dict_i,
            sanitize_prefix(f"{args.emitter_name}_{idx:02d}"),
            existing_ids,
        )
        replace_inline_defs_with_refs(
            remapped_emitter_scene_i,
            top_level_defined_ids(remapped_emitter_scene_i),
        )
        for key, value in remapped_emitter_scene_i.items():
            scene_dict[key] = value
        existing_ids = {str(key) for key in scene_dict.keys() if not str(key).startswith("__")}
        collect_defined_ids(scene_dict, existing_ids)

        sphere_center_i, sphere_radius_i = compute_emitter_world_sphere(
            args.emitter_path,
            normalize_mode=args.normalize_mode,
            scale=args_i.scale,
            translate=emitter_translate_i,
        )
        sphere_center_i = np.asarray(sphere_center_i, dtype=np.float32).reshape(3)
        sphere_radius_i = float(sphere_radius_i)
        if sphere_radius_i <= 0.0:
            raise ValueError(f"Invalid bounding sphere radius for xml_file={args.emitter_path}")

        per_instance.append({
            "translate": emitter_translate_i,
            "scale": [float(v) for v in args_i.scale],
            "emitter_scene_dict": remapped_emitter_scene_i,
            "connector_path": None if connector_info_i is None else connector_info_i["path"],
            "connector_scene_dict": remapped_connector_scene_i,
            "connector_translate_delta": None if connector_info_i is None else connector_info_i["translate_delta"],
            "connector_bbox": None if connector_info_i is None else connector_info_i["bbox"],
            "sphere_center": sphere_center_i,
            "sphere_radius": sphere_radius_i,
            "shell_center": sphere_center_i,
            "shell_radius": sphere_radius_i * SPHERE_RADIUS_SHELL_MULTIPLIER,
        })

    sensor_key, width, height = configure_sensor_scene(
        scene_dict,
        args,
        width_provided=width_provided,
        height_provided=height_provided,
        emitter_only_width_height_override=True,
    )

    first_instance = per_instance[0]
    sphere_center = first_instance["sphere_center"]
    sphere_radius = float(first_instance["sphere_radius"])
    shell_center = first_instance["shell_center"]
    shell_radius = float(first_instance["shell_radius"])
    if n_instances == 1:
        auto_camera_target = shell_center.tolist()
        auto_camera_radius = float(shell_radius) * 2.0
    else:
        all_centers = np.stack([p["shell_center"] for p in per_instance], axis=0)
        auto_camera_target_arr = all_centers.mean(axis=0)
        auto_camera_target = auto_camera_target_arr.tolist()
        auto_camera_radius = max(
            float(np.linalg.norm(p["shell_center"] - auto_camera_target_arr) + p["shell_radius"])
            for p in per_instance
        ) * 2.0

    first_hit_config = None
    if getattr(args, "first_hit_render_xy", None) is not None:
        first_hit_config = _compute_first_hit_anchor(
            args,
            luminaire_center=auto_camera_target,
            flip_y=flip_first_hit_y,
        )
        configure_first_hit_render_sensor(scene_dict, sensor_key=sensor_key, first_hit_config=first_hit_config)

    center_on_luminaire = bool(getattr(args, "center_on_luminaire", False))
    scene_origin, scene_target, scene_up = _extract_scene_camera_pose(scene_dict, sensor_key)
    scene_origin_np = np.asarray(scene_origin, dtype=np.float32)
    scene_target_np = np.asarray(scene_target, dtype=np.float32)
    origin_translate = (
        np.asarray(getattr(args, "camera_origin_translate", None), dtype=np.float32).reshape(3)
        if getattr(args, "camera_origin_translate", None) is not None
        else np.zeros(3, dtype=np.float32)
    )
    target_translate = (
        np.asarray(getattr(args, "camera_target_translate", None), dtype=np.float32).reshape(3)
        if getattr(args, "camera_target_translate", None) is not None
        else np.zeros(3, dtype=np.float32)
    )
    up_translate = (
        np.asarray(getattr(args, "camera_up_translate", None), dtype=np.float32).reshape(3)
        if getattr(args, "camera_up_translate", None) is not None
        else np.zeros(3, dtype=np.float32)
    )
    update_camera = (
        getattr(args, "n_views", None) is not None
        or getattr(args, "camera_origin", None) is not None
        or getattr(args, "camera_target", None) is not None
        or getattr(args, "camera_up", None) is not None
        or getattr(args, "camera_origin_translate", None) is not None
        or getattr(args, "camera_target_translate", None) is not None
        or getattr(args, "camera_up_translate", None) is not None
        or center_on_luminaire
    )
    target = None
    if update_camera:
        uses_scene_pose_target = False
        if getattr(args, "camera_target", None) is not None:
            target = [float(v) for v in args.camera_target]
        elif center_on_luminaire:
            target = auto_camera_target
        elif getattr(args, "n_views", None) is not None:
            target = auto_camera_target
        elif (
            getattr(args, "camera_origin_translate", None) is not None
            or getattr(args, "camera_target_translate", None) is not None
            or getattr(args, "camera_up", None) is not None
            or getattr(args, "camera_up_translate", None) is not None
        ):
            target = [float(v) for v in scene_target_np]
            uses_scene_pose_target = True
        elif n_instances > 1:
            target = auto_camera_target
        else:
            target = camera_target(args, first_instance["emitter_scene_dict"], scene_center)
        target_np = np.asarray(target, dtype=np.float32)
        if uses_scene_pose_target:
            target_np = target_np + origin_translate
        target = (target_np + target_translate).tolist()

    up = (
        np.asarray(getattr(args, "camera_up", None), dtype=np.float32).reshape(3)
        if getattr(args, "camera_up", None) is not None
        else np.asarray(scene_up, dtype=np.float32)
    )
    up = (up + up_translate).tolist()
    if getattr(args, "n_views", None) is not None:
        dirs = fibonacci_sphere(int(args.n_views))
        camera_radius = float(args.camera_radius) if getattr(args, "camera_radius", None) is not None else auto_camera_radius
        camera_origins = (
            np.asarray(target, dtype=np.float32)[None, :]
            + camera_radius * np.asarray(dirs, dtype=np.float32)
            + origin_translate[None, :]
        ).tolist()
    elif getattr(args, "camera_origin", None) is not None:
        camera_origins = (
            np.asarray(args.camera_origin, dtype=np.float32).reshape(-1, 3) + origin_translate[None, :]
        ).tolist()
    elif center_on_luminaire:
        existing_origin = (scene_origin_np + origin_translate).tolist()
        print(
            f"Centering camera on luminaire: keeping scene origin {existing_origin}, "
            f"re-aiming at {auto_camera_target}."
        )
        camera_origins = [existing_origin]
    elif update_camera:
        camera_origins = [(scene_origin_np + origin_translate).tolist()]
    else:
        camera_origins = [None]

    use_resolved_up = bool(
        getattr(args, "camera_up", None) is not None
        or getattr(args, "camera_up_translate", None) is not None
        or (update_camera and getattr(args, "n_views", None) is None and getattr(args, "camera_origin", None) is None)
    )

    if require_single_view and len(camera_origins) != 1:
        raise ValueError("Exporter only supports a single resolved final camera per invocation.")

    return {
        "scene_dict": scene_dict,
        "sensor_key": sensor_key,
        "width": width,
        "height": height,
        "first_hit_config": first_hit_config,
        "update_camera": update_camera,
        "target": target,
        "up": up,
        "use_resolved_up": use_resolved_up,
        "camera_origins": camera_origins,
        "scene_center": scene_center,
        "scene_anchor": scene_anchor,
        "emitter_translate": first_instance["translate"],
        "emitter_scene_dict": first_instance["emitter_scene_dict"],
        "connector_path": first_instance["connector_path"],
        "connector_scene_dict": first_instance["connector_scene_dict"],
        "connector_translate_delta": first_instance["connector_translate_delta"],
        "connector_bbox": first_instance["connector_bbox"],
        "sphere_center": sphere_center,
        "sphere_radius": sphere_radius,
        "shell_center": shell_center,
        "shell_radius": shell_radius,
        "auto_camera_target": auto_camera_target,
        "auto_camera_radius": auto_camera_radius,
        "instances": per_instance,
    }


def set_scene_integrator_path(
    scene_dict: dict[str, Any],
    *,
    integrator_type: str,
    max_depth: int,
    rr_depth: int,
    target_version: str,
) -> None:
    for key in [k for k, v in scene_dict.items() if isinstance(v, dict) and v.get("__xml_tag__") == "integrator"]:
        scene_dict.pop(key, None)
    integrator = build_path_integrator_dict(
        integrator_type=integrator_type,
        max_depth=max_depth,
        rr_depth=rr_depth,
        target_version=target_version,
        include_xml_metadata=True,
    )
    scene_dict["integrator"] = integrator


def build_path_integrator_dict(
    *,
    integrator_type: str,
    max_depth: int,
    rr_depth: int,
    target_version: str | None = None,
    include_xml_metadata: bool = False,
) -> dict[str, Any]:
    integrator = {"type": str(integrator_type)}
    if include_xml_metadata:
        integrator["__xml_tag__"] = "integrator"
    if target_version is not None and str(target_version).startswith("0.5"):
        integrator["maxDepth"] = int(max_depth)
        integrator["rrDepth"] = int(rr_depth)
    else:
        integrator["max_depth"] = int(max_depth)
        integrator["rr_depth"] = int(rr_depth)
    return integrator


def set_scene_sampler_spp(
    scene_dict: dict[str, Any],
    *,
    sensor_key: str,
    spp: int,
    target_version: str,
    use_cli_variable: bool = False,
    cli_define_name: str = "sampler_spp",
) -> str | None:
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError("Invalid sensor dictionary.")
    sampler = _get_sensor_sampler(sensor)
    if sampler is None:
        sampler = {"type": "independent", "__xml_tag__": "sampler"}
        sensor["sampler"] = sampler
    sample_key = _find_existing_key(sampler, ("sample_count", "sampleCount"), default="sampleCount" if str(target_version).startswith("0.5") else "sample_count")
    if use_cli_variable:
        sampler[sample_key] = {"__xml_scalar_tag__": "integer", "value": f"${cli_define_name}"}
        _upsert_scene_default(scene_dict, name=cli_define_name, value=int(spp))
        return cli_define_name
    sampler[sample_key] = int(spp)
    return None


def _upsert_scene_default(scene_dict: dict[str, Any], *, name: str, value: int | float | str) -> None:
    defaults = scene_dict.setdefault("__defaults__", [])
    if not isinstance(defaults, list):
        scene_dict["__defaults__"] = defaults = []
    for item in defaults:
        if isinstance(item, dict) and str(item.get("name")) == str(name):
            item["value"] = str(value)
            return
    defaults.append({"name": str(name), "value": str(value)})


def configure_scene_sampler_randomization(
    scene_dict: dict[str, Any],
    *,
    sensor_key: str,
    target_version: str,
    use_cli_variable: bool,
    cli_define_name: str = "sampler_seed",
) -> str | None:
    sensor = scene_dict.get(sensor_key)
    if not isinstance(sensor, dict):
        raise ValueError("Invalid sensor dictionary.")
    sampler = _get_sensor_sampler(sensor)
    if sampler is None:
        sampler = {"type": "independent", "__xml_tag__": "sampler"}
        sensor["sampler"] = sampler

    property_name: str | None
    if str(target_version).startswith("0.5"):
        property_name = None
    else:
        property_name = "seed"

    if property_name is None:
        return None

    if use_cli_variable:
        sampler[property_name] = {"__xml_scalar_tag__": "integer", "value": f"${cli_define_name}"}
        _upsert_scene_default(scene_dict, name=cli_define_name, value=0)
        return cli_define_name
    else:
        sampler.setdefault(property_name, 0)
        return None


def sanitize_scene_for_export(scene_dict: dict[str, Any], *, target_version: str) -> None:
    if not str(target_version).startswith("0.5"):
        return
    sensor_keys = find_sensor_keys(scene_dict)
    for sensor_key in sensor_keys:
        sensor = scene_dict.get(sensor_key)
        if not isinstance(sensor, dict):
            continue
        film = sensor.get("film")
        if isinstance(film, dict):
            film["banner"] = False
        sensor_type = str(sensor.get("type", "") or "")
        if sensor_type != "thinlens":
            sensor.pop("focus_distance", None)
            sensor.pop("focusDistance", None)


def jsonify(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonify(v) for k, v in value.items() if not str(k).startswith("__")}
    if isinstance(value, (list, tuple)):
        return [jsonify(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_render_metadata(out_dir: Path, args: argparse.Namespace, *, first_hit_config: dict[str, Any] | None) -> Path:
    payload = {"args": jsonify(vars(args))}
    if first_hit_config is not None:
        payload["first_hit"] = jsonify(first_hit_config)
    metadata_path = out_dir / "render_metadata.json"
    metadata_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return metadata_path


def save_first_hit_marker_exr(out_dir: Path, *, first_hit_config: dict[str, Any] | None) -> Path | None:
    if first_hit_config is None:
        return None
    width, height = [int(v) for v in first_hit_config["film_size"]]
    px, py = [int(v) for v in first_hit_config["pixel_xy_internal"]]
    marker = np.zeros((height, width, 3), dtype=np.float32)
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
    return out_file
