from __future__ import annotations
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

MITSUBA_VERSION_RE = re.compile(r"Mitsuba version\s+([0-9]+(?:\.[0-9]+){1,2})", re.IGNORECASE)

_SHAPE_TYPES = {
    "obj",
    "ply",
    "serialized",
    "sphere",
    "cube",
    "rectangle",
    "disk",
    "cylinder",
    "instance",
    "shapegroup",
    "mesh",
}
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
_SENSOR_TYPES = {"perspective", "thinlens", "orthographic", "spherical", "telecentric"}
_SAMPLER_TYPES = {"independent", "ldsampler", "multijitter", "stratified", "sobol"}
_FILM_TYPES = {"hdrfilm", "ldrfilm", "specfilm"}
_RFILTER_TYPES = {"tent", "box", "gaussian", "mitchell", "catmullrom"}
_FILM_DROP_KEYS_V3 = {"attachLog", "attach_log", "highQualityEdges", "high_quality_edges"}
_INTEGRATOR_DROP_KEYS_V3 = {"strictNormals", "strict_normals"}
_BITMAP_LEGACY_UV_KEYS = ("uscale", "vscale", "uoffset", "voffset")
_ROUGH_ALPHA_BSDF_TYPES = {"roughplastic", "roughconductor", "roughdielectric", "roughcoating"}
_MIN_ROUGH_ALPHA = 1.0e-4
_MAX_ROUGH_ALPHA = 1.0
_SMOOTH_ROUGHPLASTIC_ALPHA = 0.031
_REFLECTANCE_COLOR_KEYS = {
    "reflectance",
    "diffuse_reflectance",
    "diffuseReflectance",
    "specular_reflectance",
    "specularReflectance",
    "specular_transmittance",
    "specularTransmittance",
}

_NAME_CANONICAL = {
    "to_world": "to_world",
    "toWorld": "to_world",
    "sample_count": "sample_count",
    "sampleCount": "sample_count",
    "file_format": "file_format",
    "fileFormat": "file_format",
    "pixel_format": "pixel_format",
    "pixelFormat": "pixel_format",
    "fov_axis": "fov_axis",
    "fovAxis": "fov_axis",
    "near_clip": "near_clip",
    "nearClip": "near_clip",
    "far_clip": "far_clip",
    "farClip": "far_clip",
    "max_depth": "max_depth",
    "maxDepth": "max_depth",
    "rr_depth": "rr_depth",
    "rrDepth": "rr_depth",
    "direct_samples": "direct_samples",
    "directSamples": "direct_samples",
    "glossy_samples": "glossy_samples",
    "glossySamples": "glossy_samples",
    "hide_emitters": "hide_emitters",
    "hideEmitters": "hide_emitters",
    "component_format": "component_format",
    "componentFormat": "component_format",
    "attach_log": "attach_log",
    "attachLog": "attach_log",
    "high_quality_edges": "high_quality_edges",
    "highQualityEdges": "high_quality_edges",
    "face_normals": "face_normals",
    "faceNormals": "face_normals",
    "strict_normals": "strict_normals",
    "strictNormals": "strict_normals",
    "filter_type": "filter_type",
    "filterType": "filter_type",
    "diffuse_reflectance": "diffuse_reflectance",
    "diffuseReflectance": "diffuse_reflectance",
    "specular_reflectance": "specular_reflectance",
    "specularReflectance": "specular_reflectance",
    "specular_transmittance": "specular_transmittance",
    "specularTransmittance": "specular_transmittance",
    "int_ior": "int_ior",
    "intIOR": "int_ior",
    "intEta": "int_ior",
    "ext_ior": "ext_ior",
    "extIOR": "ext_ior",
    "extEta": "ext_ior",
}

_CANONICAL_TO_VERSION = {
    "3": {
        "to_world": "to_world",
        "sample_count": "sample_count",
        "file_format": "file_format",
        "pixel_format": "pixel_format",
        "fov_axis": "fov_axis",
        "near_clip": "near_clip",
        "far_clip": "far_clip",
        "max_depth": "max_depth",
        "rr_depth": "rr_depth",
        "direct_samples": "direct_samples",
        "glossy_samples": "glossy_samples",
        "hide_emitters": "hide_emitters",
        "component_format": "component_format",
        "attach_log": "attach_log",
        "high_quality_edges": "high_quality_edges",
        "face_normals": "face_normals",
        "strict_normals": "strict_normals",
        "filter_type": "filter_type",
        "diffuse_reflectance": "diffuse_reflectance",
        "specular_reflectance": "specular_reflectance",
        "specular_transmittance": "specular_transmittance",
        "int_ior": "int_ior",
        "ext_ior": "ext_ior",
    },
    "0.5": {
        "to_world": "toWorld",
        "sample_count": "sampleCount",
        "file_format": "fileFormat",
        "pixel_format": "pixelFormat",
        "fov_axis": "fovAxis",
        "near_clip": "nearClip",
        "far_clip": "farClip",
        "max_depth": "maxDepth",
        "rr_depth": "rrDepth",
        "direct_samples": "directSamples",
        "glossy_samples": "glossySamples",
        "hide_emitters": "hideEmitters",
        "component_format": "componentFormat",
        "attach_log": "attachLog",
        "high_quality_edges": "highQualityEdges",
        "face_normals": "faceNormals",
        "strict_normals": "strictNormals",
        "filter_type": "filterType",
        "diffuse_reflectance": "diffuseReflectance",
        "specular_reflectance": "specularReflectance",
        "specular_transmittance": "specularTransmittance",
        "int_ior": "intIOR",
        "ext_ior": "extIOR",
    },
}


def parse_mitsuba_version_output(text: str) -> dict[str, str]:
    match = MITSUBA_VERSION_RE.search(str(text or ""))
    if match is None:
        raise ValueError("Could not parse Mitsuba version output.")
    version = match.group(1)
    family = "0.5" if version.startswith("0.5") else "3"
    return {"family": family, "version_string": version}


def resolve_export_spp_plan(requested_spp: int, max_cli_spp: int) -> dict[str, Any]:
    requested_spp = int(requested_spp)
    max_cli_spp = int(max_cli_spp)
    if requested_spp <= 0:
        raise ValueError("requested_spp must be > 0")
    if max_cli_spp <= 0:
        raise ValueError("max_cli_spp must be > 0")

    per_pass_spp = min(requested_spp, max_cli_spp)
    full_passes = requested_spp // max_cli_spp
    remainder_spp = requested_spp % max_cli_spp
    passes: list[dict[str, int]] = []
    for idx in range(full_passes):
        passes.append({"index": idx, "spp": max_cli_spp})
    if remainder_spp > 0:
        passes.append({"index": len(passes), "spp": remainder_spp})
    if not passes:
        passes.append({"index": 0, "spp": requested_spp})

    return {
        "requested_spp": requested_spp,
        "max_cli_spp": max_cli_spp,
        "per_pass_spp": per_pass_spp,
        "full_passes": full_passes,
        "remainder_spp": remainder_spp,
        "needs_batching": requested_spp > max_cli_spp,
        "passes": passes,
    }


def map_property_name(name: str, target_version: str) -> str:
    canonical = _NAME_CANONICAL.get(name, name)
    version_key = "0.5" if str(target_version).startswith("0.5") else "3"
    return _CANONICAL_TO_VERSION.get(version_key, {}).get(canonical, name)


def strip_xml_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if str(key).startswith("__"):
                continue
            result[key] = strip_xml_metadata(item)
        return result
    if isinstance(value, list):
        return [strip_xml_metadata(item) for item in value]
    return value


def _clone_scene_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _clone_scene_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_scene_value(item) for item in value]
    return value


def _canonicalize_scene_dict_property_names_in_place(node: Any, *, is_root: bool = False) -> None:
    if isinstance(node, dict):
        for value in list(node.values()):
            _canonicalize_scene_dict_property_names_in_place(value, is_root=False)
        if is_root:
            return
        for key in list(node.keys()):
            if key in {"type", "id"} or str(key).startswith("__"):
                continue
            mapped_key = map_property_name(str(key), "3")
            if mapped_key == key:
                continue
            value = node.pop(key)
            if mapped_key in node:
                continue
            node[mapped_key] = value
        return
    if isinstance(node, list):
        for item in node:
            _canonicalize_scene_dict_property_names_in_place(item, is_root=False)


def prepare_scene_dict_for_mitsuba_dict_load(scene_dict: dict[str, Any]) -> dict[str, Any]:
    ready_scene_dict = _clone_scene_value(scene_dict)
    _canonicalize_scene_dict_property_names_in_place(ready_scene_dict, is_root=True)
    convert_legacy_scene_dict_to_v3(ready_scene_dict)
    return strip_xml_metadata(ready_scene_dict)


def _collect_numbered_children(node: dict[str, Any], tag: str) -> list[tuple[str, dict[str, Any]]]:
    children: list[tuple[str, dict[str, Any]]] = []
    direct = node.get(tag)
    if isinstance(direct, dict):
        children.append((tag, direct))

    prefix = f"{tag}_"
    numbered: list[tuple[int, str, dict[str, Any]]] = []
    for key, value in node.items():
        if not isinstance(value, dict) or not str(key).startswith(prefix):
            continue
        suffix = str(key)[len(prefix):]
        if suffix.isdigit():
            numbered.append((int(suffix), str(key), value))
        else:
            numbered.append((10**9, str(key), value))

    numbered.sort(key=lambda item: (item[0], item[1]))
    for _, key, value in numbered:
        children.append((key, value))
    return children


def _replace_numbered_children(node: dict[str, Any], tag: str, children: list[dict[str, Any]]) -> None:
    node.pop(tag, None)
    prefix = f"{tag}_"
    for key in [key for key in list(node.keys()) if str(key).startswith(prefix)]:
        node.pop(key, None)
    if not children:
        return
    if len(children) == 1:
        node[tag] = children[0]
        return
    for index, child in enumerate(children):
        node[f"{tag}_{index}"] = child


def _parse_float_sequence(value: Any) -> list[float] | None:
    if isinstance(value, (list, tuple)):
        try:
            return [float(v) for v in value]
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        tokens = [token for token in re.split(r"[\s,]+", value.strip()) if token]
        if not tokens:
            return None
        try:
            return [float(token) for token in tokens]
        except ValueError:
            return None
    return None


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _build_legacy_bitmap_uv_transform(
    *,
    uscale: float,
    vscale: float,
    uoffset: float,
    voffset: float,
    existing_transform: Any | None = None,
) -> Any:
    import mitsuba as mi

    try:
        transform_type = mi.ScalarTransform4f
    except AttributeError:
        variants = list(mi.variants())
        preferred = "scalar_rgb" if "scalar_rgb" in variants else variants[0]
        mi.set_variant(preferred)
        transform_type = mi.ScalarTransform4f

    transform = (
        transform_type.translate([uoffset, voffset, 0.0])
        @ transform_type.scale([uscale, vscale, 1.0])
    )
    if existing_transform is not None:
        transform = transform @ existing_transform
    return transform


def _clamp_rough_alpha_for_mitsuba_v3(node: dict[str, Any]) -> None:
    alpha_value = _coerce_float(node.get("alpha"))
    if alpha_value is None:
        return
    if alpha_value <= 0.0:
        node["alpha"] = _MIN_ROUGH_ALPHA
    elif alpha_value > _MAX_ROUGH_ALPHA:
        node["alpha"] = _MAX_ROUGH_ALPHA


def _normalize_legacy_reflectance_color_for_mitsuba_v3(node: dict[str, Any], *, parent_key: str | None) -> None:
    if parent_key not in _REFLECTANCE_COLOR_KEYS or node.get("type") not in {"rgb", "srgb"}:
        return
    values = _parse_float_sequence(node.get("value"))
    if values is None or not values:
        return
    max_value = max(values)
    min_value = min(values)
    if max_value > 1.0 and 0.0 <= min_value and max_value <= 255.0:
        node["value"] = [min(1.0, max(0.0, value / 255.0)) for value in values]


def _collapse_smooth_roughplastic_for_mitsuba_v3(node: dict[str, Any]) -> None:
    if node.get("type") != "roughplastic":
        return
    alpha_value = _coerce_float(node.get("alpha"))
    if alpha_value is None or alpha_value > _SMOOTH_ROUGHPLASTIC_ALPHA:
        return
    node["type"] = "plastic"
    node.pop("alpha", None)
    node.pop("distribution", None)


def _build_blend_bsdf(children: list[dict[str, Any]], weights: list[float]) -> dict[str, Any]:
    if len(children) != len(weights):
        raise ValueError("children and weights must have the same length")
    if len(children) < 2:
        raise ValueError("blendbsdf conversion requires at least two child BSDFs")

    if len(children) == 2:
        total = weights[0] + weights[1]
        weight = 0.5 if total <= 0.0 else float(weights[1] / total)
        return {
            "type": "blendbsdf",
            "__xml_tag__": "bsdf",
            "weight": weight,
            "bsdf_0": children[0],
            "bsdf_1": children[1],
        }

    rest = _build_blend_bsdf(children[1:], weights[1:])
    total = float(sum(weights))
    rest_weight = 0.5 if total <= 0.0 else float(sum(weights[1:]) / total)
    return {
        "type": "blendbsdf",
        "__xml_tag__": "bsdf",
        "weight": rest_weight,
        "bsdf_0": children[0],
        "bsdf_1": rest,
    }


def convert_legacy_scene_dict_to_v3(scene_dict: dict[str, Any]) -> dict[str, Any]:
    def visit(node: Any, *, parent_key: str | None = None) -> None:
        if isinstance(node, dict):
            for key, value in list(node.items()):
                if str(key).startswith("__"):
                    continue
                visit(value, parent_key=str(key))

            node_type = str(node.get("type", "") or "")
            node_tag = str(node.get("__xml_tag__", "") or "")

            _normalize_legacy_reflectance_color_for_mitsuba_v3(node, parent_key=parent_key)

            if node_tag == "film" or (parent_key == "film" and node_type in _FILM_TYPES):
                for key in _FILM_DROP_KEYS_V3:
                    node.pop(key, None)

            if node_tag == "integrator" or parent_key == "integrator":
                for key in _INTEGRATOR_DROP_KEYS_V3:
                    node.pop(key, None)

            if node_tag == "sensor" and node_type != "thinlens":
                node.pop("focus_distance", None)
                node.pop("focusDistance", None)

            if node_type == "bitmap":
                legacy_uv = {
                    key: _coerce_float(node.pop(key))
                    for key in _BITMAP_LEGACY_UV_KEYS
                    if key in node
                }
                if legacy_uv:
                    node["to_uv"] = _build_legacy_bitmap_uv_transform(
                        uscale=legacy_uv.get("uscale") if legacy_uv.get("uscale") is not None else 1.0,
                        vscale=legacy_uv.get("vscale") if legacy_uv.get("vscale") is not None else 1.0,
                        uoffset=legacy_uv.get("uoffset") if legacy_uv.get("uoffset") is not None else 0.0,
                        voffset=legacy_uv.get("voffset") if legacy_uv.get("voffset") is not None else 0.0,
                        existing_transform=node.get("to_uv"),
                    )

            if node_type in _ROUGH_ALPHA_BSDF_TYPES:
                _clamp_rough_alpha_for_mitsuba_v3(node)

            if node_type in {"conductor", "roughconductor"}:
                for key in ("int_ior", "intIOR", "intEta", "ext_ior", "extIOR", "extEta"):
                    node.pop(key, None)

            if node_type == "roughcoating":
                bsdf_children = [child for _, child in _collect_numbered_children(node, "bsdf")]
                if bsdf_children:
                    replacement = bsdf_children[0]
                    replacement["__xml_tag__"] = node.get("__xml_tag__", replacement.get("__xml_tag__", "bsdf"))
                    if "id" in node and "id" not in replacement:
                        replacement["id"] = node["id"]
                    node.clear()
                    node.update(replacement)

            if node_type in {"plastic", "roughplastic"}:
                if "reflectance" in node and "diffuse_reflectance" not in node and "diffuseReflectance" not in node:
                    node["diffuse_reflectance"] = node.pop("reflectance")

            if node_type == "roughplastic":
                _collapse_smooth_roughplastic_for_mitsuba_v3(node)
            elif node_type == "diffuse":
                if "diffuse_reflectance" in node and "reflectance" not in node:
                    node["reflectance"] = node.pop("diffuse_reflectance")
                elif "diffuseReflectance" in node and "reflectance" not in node:
                    node["reflectance"] = node.pop("diffuseReflectance")

            if node_type == "bumpmap":
                texture_children = _collect_numbered_children(node, "texture")
                if texture_children:
                    texture_node = texture_children[0][1]
                    if texture_node.get("type") == "scale":
                        scale_value = _coerce_float(texture_node.get("scale"))
                        nested_textures = [child for _, child in _collect_numbered_children(texture_node, "texture")]
                        if nested_textures:
                            if scale_value is not None:
                                node["scale"] = scale_value
                            bump_texture = nested_textures[0]
                            if isinstance(bump_texture, dict) and bump_texture.get("type") == "bitmap":
                                bump_texture.setdefault("raw", True)
                            _replace_numbered_children(node, "texture", [bump_texture])
                    elif texture_node.get("type") == "bitmap":
                        texture_node.setdefault("raw", True)

            if node_type == "mixturebsdf":
                bsdf_children = [child for _, child in _collect_numbered_children(node, "bsdf")]
                if len(bsdf_children) >= 2:
                    weights = _parse_float_sequence(node.get("weights"))
                    if weights is None:
                        weights = [1.0] * len(bsdf_children)
                    if len(weights) == len(bsdf_children):
                        converted = _build_blend_bsdf(bsdf_children, weights)
                        converted["__xml_tag__"] = node.get("__xml_tag__", "bsdf")
                        if "id" in node:
                            converted["id"] = node["id"]
                        node.clear()
                        node.update(converted)
        elif isinstance(node, list):
            for item in node:
                visit(item, parent_key=parent_key)

    visit(scene_dict)
    return scene_dict


def _format_float(value: float) -> str:
    return f"{float(value):.9g}"


def _format_sequence(values: list[float] | tuple[float, ...]) -> str:
    return " ".join(_format_float(v) for v in values)


def _normalize_rgb_values(values: list[float] | tuple[float, ...]) -> list[float]:
    rgb_values = [float(v) for v in values]
    if len(rgb_values) == 1:
        return [rgb_values[0]] * 3
    return rgb_values


def _is_transform_value(value: Any) -> bool:
    return hasattr(value, "matrix")


def _transform_matrix_string(transform: Any) -> str:
    matrix = np.array(transform.matrix, dtype=np.float64).reshape(4, 4)
    return " ".join(_format_float(v) for v in matrix.reshape(-1))


def _is_rgb_node(node: dict[str, Any]) -> bool:
    return node.get("type") in {"rgb", "srgb"} and "value" in node


def _is_ref_node(node: dict[str, Any]) -> bool:
    return node.get("type") == "ref" and "id" in node


def _is_scalar_placeholder_node(node: dict[str, Any]) -> bool:
    return "__xml_scalar_tag__" in node and "value" in node


def _infer_plugin_tag(key: str, node: dict[str, Any], *, top_level: bool) -> str:
    tag = node.get("__xml_tag__")
    if isinstance(tag, str) and tag:
        return tag
    node_type = str(node.get("type", "") or "")
    if key in {"integrator", "sensor", "sampler", "film", "rfilter", "emitter", "shape", "bsdf", "texture"}:
        return key
    if node_type in _EMITTER_TYPES:
        return "emitter"
    if node_type in _SENSOR_TYPES or ("film" in node and "sampler" in node):
        return "sensor"
    if node_type in _SAMPLER_TYPES or "sample_count" in node or "sampleCount" in node:
        return "sampler"
    if node_type in _FILM_TYPES or "pixel_format" in node or "pixelFormat" in node:
        return "film"
    if node_type in _RFILTER_TYPES:
        return "rfilter"
    if node_type in _SHAPE_TYPES or any(name in node for name in ("filename", "bsdf", "emitter", "to_world", "toWorld")):
        return "shape"
    if top_level:
        return "bsdf"
    if any(name in node for name in ("filename", "filter_type", "filterType")):
        return "texture"
    return "bsdf"


def _append_scalar_property(parent: ET.Element, name: str, value: Any, target_version: str) -> None:
    mapped_name = map_property_name(name, target_version)
    if isinstance(value, bool):
        elem = ET.SubElement(parent, "boolean")
        elem.set("name", mapped_name)
        elem.set("value", "true" if value else "false")
        return
    if isinstance(value, int) and not isinstance(value, bool):
        elem = ET.SubElement(parent, "integer")
        elem.set("name", mapped_name)
        elem.set("value", str(int(value)))
        return
    if isinstance(value, float):
        elem = ET.SubElement(parent, "float")
        elem.set("name", mapped_name)
        elem.set("value", _format_float(value))
        return
    if isinstance(value, str):
        elem = ET.SubElement(parent, "string")
        elem.set("name", mapped_name)
        elem.set("value", value)
        return
    raise TypeError(f"Unsupported scalar property type for '{name}': {type(value)!r}")


def _append_scalar_placeholder_property(parent: ET.Element, name: str, node: dict[str, Any], target_version: str) -> None:
    tag = str(node["__xml_scalar_tag__"])
    if tag not in {"integer", "float", "string", "boolean"}:
        raise TypeError(f"Unsupported XML scalar tag for '{name}': {tag!r}")
    elem = ET.SubElement(parent, tag)
    elem.set("name", map_property_name(name, target_version))
    elem.set("value", str(node["value"]))


def _append_transform(parent: ET.Element, name: str, value: Any, target_version: str) -> None:
    elem = ET.SubElement(parent, "transform")
    elem.set("name", map_property_name(name, target_version))
    matrix = ET.SubElement(elem, "matrix")
    matrix.set("value", _transform_matrix_string(value))


def _append_rgb_property(parent: ET.Element, name: str, node: dict[str, Any], target_version: str) -> None:
    tag = str(node.get("type", "rgb"))
    if not str(target_version).startswith("0.5") and tag == "srgb":
        tag = "rgb"
    elem = ET.SubElement(parent, tag)
    elem.set("name", map_property_name(name, target_version))
    elem.set("value", _format_sequence(_normalize_rgb_values(node.get("value", []))))


def _append_legacy_mask_opacity(parent: ET.Element, name: str, value: float, target_version: str) -> None:
    elem = ET.SubElement(parent, "spectrum")
    elem.set("name", map_property_name(name, target_version))
    elem.set("value", _format_float(float(value)))


def _append_ref_property(
    parent: ET.Element,
    name: str,
    node: dict[str, Any],
    target_version: str,
    *,
    parent_tag: str,
) -> None:
    elem = ET.SubElement(parent, "ref")
    omit_name = str(target_version).startswith("0.5") and parent_tag == "shape" and name == "bsdf"
    if name != "ref" and not omit_name:
        elem.set("name", map_property_name(name, target_version))
    elem.set("id", str(node["id"]))


def _serialize_plugin_node(tag: str, key: str, node: dict[str, Any], target_version: str, *, top_level: bool) -> ET.Element:
    elem = ET.Element(tag)
    node_type = str(node.get("type", "") or "")
    if "type" in node and node["type"] is not None:
        elem.set("type", node_type)
    if "id" in node and node["id"] is not None:
        elem.set("id", str(node["id"]))
    elif top_level and key not in {"integrator", "sensor"} and key != tag:
        elem.set("id", str(key))

    for child_key, child_value in node.items():
        if child_key in {"type", "id"} or str(child_key).startswith("__"):
            continue
        if child_value is None:
            continue
        if _is_transform_value(child_value):
            _append_transform(elem, child_key, child_value, target_version)
            continue
        if isinstance(child_value, dict):
            if _is_ref_node(child_value):
                _append_ref_property(elem, child_key, child_value, target_version, parent_tag=tag)
                continue
            if _is_scalar_placeholder_node(child_value):
                _append_scalar_placeholder_property(elem, child_key, child_value, target_version)
                continue
            if _is_rgb_node(child_value):
                _append_rgb_property(elem, child_key, child_value, target_version)
                continue
            child_tag = _infer_plugin_tag(child_key, child_value, top_level=False)
            child_elem = _serialize_plugin_node(child_tag, child_key, child_value, target_version, top_level=False)
            if child_tag not in {"shape", "bsdf", "emitter", "sensor", "sampler", "film", "texture", "rfilter", "integrator"}:
                child_elem.tag = child_tag
            if child_tag not in {"shape", "bsdf", "emitter", "sensor", "sampler", "film", "rfilter", "integrator"}:
                child_elem.set("name", map_property_name(child_key, target_version))
            elif child_tag == "texture" and child_key != "texture":
                child_elem.set("name", map_property_name(child_key, target_version))
            elem.append(child_elem)
            continue
        if isinstance(child_value, (bool, int, float, str)):
            if (
                str(target_version).startswith("0.5")
                and tag == "bsdf"
                and node_type == "mask"
                and child_key == "opacity"
                and isinstance(child_value, (int, float))
            ):
                _append_legacy_mask_opacity(elem, child_key, float(child_value), target_version)
                continue
            _append_scalar_property(elem, child_key, child_value, target_version)
            continue
        raise TypeError(f"Unsupported value for key '{child_key}': {type(child_value)!r}")
    return elem


def write_scene_dict_xml(scene_dict: dict[str, Any], out_path: str | Path, *, target_version: str) -> Path:
    target_version = "0.5" if str(target_version).startswith("0.5") else "3"
    root = ET.Element("scene")
    root.set("version", "0.5.0" if target_version == "0.5" else "3.0.0")

    defaults = scene_dict.get("__defaults__", [])
    for item in defaults:
        elem = ET.SubElement(root, "default")
        elem.set("name", str(item["name"]))
        elem.set("value", str(item["value"]))

    ordered_items: list[tuple[str, Any]] = []
    for key, value in scene_dict.items():
        if str(key).startswith("__"):
            continue
        ordered_items.append((key, value))

    def _sort_key(item: tuple[str, Any]) -> tuple[int, str]:
        key, value = item
        if not isinstance(value, dict):
            return (99, str(key))
        tag = _infer_plugin_tag(str(key), value, top_level=True)
        order = {
            "integrator": 0,
            "sensor": 1,
            "emitter": 2,
            "bsdf": 3,
            "shape": 4,
        }.get(tag, 50)
        return (order, str(key))

    for key, value in sorted(ordered_items, key=_sort_key):
        if not isinstance(value, dict):
            continue
        tag = _infer_plugin_tag(str(key), value, top_level=True)
        root.append(_serialize_plugin_node(tag, str(key), value, target_version, top_level=True))

    tree = ET.ElementTree(root)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="    ")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def write_batch_manifest(
    out_path: str | Path,
    *,
    plan: dict[str, Any],
    scene_xml: str | Path,
    final_output: str | Path,
    target_version: str,
    mitsuba_bin: str,
    mitsuba_mode: str | None,
    cli_define_name: str | None = None,
    cli_spp_define_name: str | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    passes = []
    scene_xml = str(Path(scene_xml).resolve())
    final_output = str(Path(final_output).resolve())
    pass_dir = out_path.parent / f"{out_path.stem}_passes"
    for pass_info in plan["passes"]:
        delta_spp = int(pass_info["spp"])
        pass_name = f"pass_{int(pass_info['index']):04d}_{delta_spp}spp.exr"
        pass_output = pass_dir / pass_name
        passes.append(
            {
                "index": int(pass_info["index"]),
                "spp": delta_spp,
                "seed": int(pass_info["index"]) + 1,
                "output": str(pass_output.resolve()),
            }
        )

    payload = {
        "scene_xml": scene_xml,
        "final_output": final_output,
        "requested_spp": int(plan["requested_spp"]),
        "max_cli_spp": int(plan["max_cli_spp"]),
        "per_pass_spp": int(plan["per_pass_spp"]),
        "needs_batching": bool(plan["needs_batching"]),
        "target_version": "0.5" if str(target_version).startswith("0.5") else "3",
        "mitsuba_bin": str(mitsuba_bin),
        "mitsuba_mode": str(mitsuba_mode or ""),
        "cli_define_name": str(cli_define_name or ""),
        "cli_spp_define_name": str(cli_spp_define_name or ""),
        "passes": passes,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def write_batch_helper_ps1(
    out_path: str | Path,
    *,
    manifest_path: str | Path,
    exporter_script: str | Path,
    python_executable: str,
) -> Path:
    out_path = Path(out_path)
    manifest_path = Path(manifest_path).resolve()
    exporter_script = Path(exporter_script).resolve()
    timing_log_path = out_path.with_name("timing.log").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    script = f"""param(
    [string]$MitsubaBin = ""
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$manifestPath = "{manifest_path}"
$manifest = Get-Content -Raw $manifestPath | ConvertFrom-Json
$timingLogPath = "{timing_log_path}"
$totalStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$completedPasses = 0
$acceptedExitCodes = @(-1073741819, 3221225477)
$runTag = "run_{{0}}_pid{{1}}" -f ([DateTime]::Now.ToString("yyyyMMdd_HHmmss")), $PID
$runtimeManifestPath = Join-Path (Split-Path -Parent $manifestPath) ("{{0}}.{{1}}.json" -f [System.IO.Path]::GetFileNameWithoutExtension($manifestPath), $runTag)
$finalOutput = [string]$manifest.final_output
$finalOutputDir = Split-Path -Parent $finalOutput
if (-not [string]::IsNullOrWhiteSpace($finalOutputDir)) {{
    New-Item -ItemType Directory -Force -Path $finalOutputDir | Out-Null
}}
$finalOutputTemp = Join-Path $finalOutputDir ("{{0}}__{{1}}{{2}}" -f [System.IO.Path]::GetFileNameWithoutExtension($finalOutput), $runTag, [System.IO.Path]::GetExtension($finalOutput))
$manifest.final_output = $finalOutputTemp

Add-Content -Path $timingLogPath -Value ("[{{0}}] START helper={{1}} manifest={{2}} run_tag={{3}} wall_seconds={{4:N3}}" -f ([DateTime]::Now.ToString("s")), "{out_path.name}", $manifestPath, $runTag, $totalStopwatch.Elapsed.TotalSeconds)

if ([string]::IsNullOrWhiteSpace($MitsubaBin)) {{
    $MitsubaBin = $manifest.mitsuba_bin
}}

foreach ($pass in $manifest.passes) {{
    $passOut = [string]$pass.output
    $passSeed = [int]$pass.seed
    $passIndex = [int]$pass.index
    $passSpp = [int]$pass.spp
    $passDir = Split-Path -Parent $passOut
    if (-not [string]::IsNullOrWhiteSpace($passDir)) {{
        New-Item -ItemType Directory -Force -Path $passDir | Out-Null
    }}
    $passTempOut = Join-Path $passDir ("{{0}}__{{1}}{{2}}" -f [System.IO.Path]::GetFileNameWithoutExtension($passOut), $runTag, [System.IO.Path]::GetExtension($passOut))
    $passLogPath = Join-Path $passDir ("{{0}}__{{1}}.log" -f [System.IO.Path]::GetFileNameWithoutExtension($passOut), $runTag)
    $pass.output = $passTempOut
    $defineArgs = @()
    if (-not [string]::IsNullOrWhiteSpace($manifest.cli_spp_define_name)) {{
        $defineArgs += "-D"
        $defineArgs += "$($manifest.cli_spp_define_name)=$passSpp"
    }}
    if (-not [string]::IsNullOrWhiteSpace($manifest.cli_define_name)) {{
        $defineArgs += "-D"
        $defineArgs += "$($manifest.cli_define_name)=$passSeed"
    }}
    $passStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $passStatus = "success"
    $passNote = ""
    try {{
        if ($manifest.target_version -eq "3") {{
            if ([string]::IsNullOrWhiteSpace($manifest.mitsuba_mode)) {{
                & $MitsubaBin @defineArgs -o $passTempOut $manifest.scene_xml *>&1 | Tee-Object -FilePath $passLogPath
            }} else {{
                & $MitsubaBin -m $manifest.mitsuba_mode @defineArgs -o $passTempOut $manifest.scene_xml *>&1 | Tee-Object -FilePath $passLogPath
            }}
        }} else {{
            & $MitsubaBin @defineArgs -o $passTempOut $manifest.scene_xml *>&1 | Tee-Object -FilePath $passLogPath
        }}
        if ($LASTEXITCODE -ne 0) {{
            throw "Mitsuba exited with code $LASTEXITCODE"
        }}
    }} catch {{
        $exitCode = [int64]$LASTEXITCODE
        $outputItem = Get-Item -LiteralPath $passTempOut -ErrorAction SilentlyContinue
        $outputBytes = if ($null -ne $outputItem) {{ [int64]$outputItem.Length }} else {{ 0 }}
        if (($acceptedExitCodes -contains $exitCode) -and $outputBytes -gt 0) {{
            $passStatus = "accepted_nonzero_exit"
            $passNote = "exit_code=$exitCode output_bytes=$outputBytes"
            $global:LASTEXITCODE = 0
        }} else {{
            $passStopwatch.Stop()
            Add-Content -Path $timingLogPath -Value ("[{{0}}] PASS index={{1}} spp={{2}} seed={{3}} pass_seconds={{4:N3}} wall_seconds={{5:N3}} status=failure output={{6}} render_log={{7}} error={{8}}" -f ([DateTime]::Now.ToString("s")), $passIndex, $passSpp, $passSeed, $passStopwatch.Elapsed.TotalSeconds, $totalStopwatch.Elapsed.TotalSeconds, $passTempOut, $passLogPath, $_.Exception.Message)
            throw
        }}
    }}
    $passStopwatch.Stop()
    $completedPasses += 1
    Add-Content -Path $timingLogPath -Value ("[{{0}}] PASS index={{1}} spp={{2}} seed={{3}} pass_seconds={{4:N3}} wall_seconds={{5:N3}} status={{6}} output={{7}} render_log={{8}} note={{9}}" -f ([DateTime]::Now.ToString("s")), $passIndex, $passSpp, $passSeed, $passStopwatch.Elapsed.TotalSeconds, $totalStopwatch.Elapsed.TotalSeconds, $passStatus, $passTempOut, $passLogPath, $passNote)
}}

$mergeLogPath = Join-Path $finalOutputDir ("merge__{{0}}.log" -f $runTag)
Add-Content -Path $timingLogPath -Value ("[{{0}}] MERGE status=starting wall_seconds={{1:N3}} runtime_manifest={{2}} merge_log={{3}}" -f ([DateTime]::Now.ToString("s")), $totalStopwatch.Elapsed.TotalSeconds, $runtimeManifestPath, $mergeLogPath)

try {{
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -Path $runtimeManifestPath -Encoding UTF8
    & "{python_executable}" "{exporter_script}" --merge_passes "$runtimeManifestPath" *>&1 | Tee-Object -FilePath $mergeLogPath
    if ($LASTEXITCODE -ne 0) {{
        throw "Merge command exited with code $LASTEXITCODE"
    }}
}} catch {{
    $exitCode = [int64]$LASTEXITCODE
    $outputItem = Get-Item -LiteralPath $finalOutputTemp -ErrorAction SilentlyContinue
    $outputBytes = if ($null -ne $outputItem) {{ [int64]$outputItem.Length }} else {{ 0 }}
    if (($acceptedExitCodes -contains $exitCode) -and $outputBytes -gt 0) {{
        $global:LASTEXITCODE = 0
        Add-Content -Path $timingLogPath -Value ("[{{0}}] MERGE status=accepted_nonzero_exit wall_seconds={{1:N3}} final_output={{2}} merge_log={{3}} note=exit_code={{4}} output_bytes={{5}}" -f ([DateTime]::Now.ToString("s")), $totalStopwatch.Elapsed.TotalSeconds, $finalOutputTemp, $mergeLogPath, $exitCode, $outputBytes)
    }} else {{
        $totalStopwatch.Stop()
        Add-Content -Path $timingLogPath -Value ("[{{0}}] MERGE status=failure wall_seconds={{1:N3}} final_output={{2}} merge_log={{3}} error={{4}}" -f ([DateTime]::Now.ToString("s")), $totalStopwatch.Elapsed.TotalSeconds, $finalOutputTemp, $mergeLogPath, $_.Exception.Message)
        Add-Content -Path $timingLogPath -Value ("[{{0}}] TOTAL completed_passes={{1}} total_seconds={{2:N3}} status=failure final_output={{3}} temp_final_output={{4}} runtime_manifest={{5}} merge_log={{6}} error={{7}}" -f ([DateTime]::Now.ToString("s")), $completedPasses, $totalStopwatch.Elapsed.TotalSeconds, $finalOutput, $finalOutputTemp, $runtimeManifestPath, $mergeLogPath, $_.Exception.Message)
        throw
    }}
}}

try {{
    Copy-Item -LiteralPath $finalOutputTemp -Destination $finalOutput -Force
    $totalStopwatch.Stop()
    Add-Content -Path $timingLogPath -Value ("[{{0}}] MERGE status=success wall_seconds={{1:N3}} final_output={{2}} merge_log={{3}}" -f ([DateTime]::Now.ToString("s")), $totalStopwatch.Elapsed.TotalSeconds, $finalOutputTemp, $mergeLogPath)
    Add-Content -Path $timingLogPath -Value ("[{{0}}] TOTAL completed_passes={{1}} total_seconds={{2:N3}} status=success final_output={{3}} temp_final_output={{4}} runtime_manifest={{5}} merge_log={{6}}" -f ([DateTime]::Now.ToString("s")), $completedPasses, $totalStopwatch.Elapsed.TotalSeconds, $finalOutput, $finalOutputTemp, $runtimeManifestPath, $mergeLogPath)
}} catch {{
    $totalStopwatch.Stop()
    Add-Content -Path $timingLogPath -Value ("[{{0}}] TOTAL completed_passes={{1}} total_seconds={{2:N3}} status=failure final_output={{3}} temp_final_output={{4}} runtime_manifest={{5}} merge_log={{6}} error={{7}}" -f ([DateTime]::Now.ToString("s")), $completedPasses, $totalStopwatch.Elapsed.TotalSeconds, $finalOutput, $finalOutputTemp, $runtimeManifestPath, $mergeLogPath, $_.Exception.Message)
    throw
}}
"""
    out_path.write_text(script, encoding="utf-8")
    return out_path


def merge_pass_exrs(manifest_path: str | Path) -> Path:
    import cv2

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    final_output = Path(manifest["final_output"])
    total_weight = 0.0
    accum = None
    for pass_info in manifest["passes"]:
        img = cv2.imread(str(pass_info["output"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read EXR pass: {pass_info['output']}")
        if img.ndim == 2:
            img = img[..., None]
        if img.shape[-1] >= 3:
            img = img[..., :3]
        img = img[..., ::-1].astype(np.float32, copy=False)
        bad_mask = ~np.isfinite(img)
        bad_count = int(np.count_nonzero(bad_mask))
        if bad_count:
            total_values = int(img.size)
            pct = 100.0 * bad_count / max(total_values, 1)
            print(
                f"[Merge][warn] {bad_count}/{total_values} ({pct:.6f}%) non-finite value(s) "
                f"in {pass_info['output']}; zeroing before accumulation."
            )
            img = np.where(bad_mask, np.float32(0.0), img)
        weight = float(pass_info["spp"])
        if accum is None:
            accum = img * weight
        else:
            if img.shape != accum.shape:
                raise ValueError(f"Shape mismatch while merging EXRs: {img.shape} vs {accum.shape}")
            accum += img * weight
        total_weight += weight
    if accum is None or total_weight <= 0.0:
        raise ValueError("No EXR passes found in manifest.")
    accum /= total_weight
    accum_bad_mask = ~np.isfinite(accum)
    accum_bad_count = int(np.count_nonzero(accum_bad_mask))
    if accum_bad_count:
        total_values = int(accum.size)
        pct = 100.0 * accum_bad_count / max(total_values, 1)
        print(
            f"[Merge][warn] {accum_bad_count}/{total_values} ({pct:.6f}%) non-finite value(s) "
            "remained after accumulation; zeroing before writing the final EXR."
        )
        accum = np.where(accum_bad_mask, np.float32(0.0), accum)
    final_output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(final_output), accum[..., ::-1])
    return final_output
