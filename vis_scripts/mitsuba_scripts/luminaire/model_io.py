from __future__ import annotations

import glob
import hashlib
import os
import re
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb")

repo_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from configs.config_namespace import CfgNamespace
from utils.transforms_torch import world_to_local_torch
from utils.utils import (
    bounding_sphere_from_vertices,
    load_mitsuba_scene_with_integrator_fallback,
    map_directions_to_2D_torch,
    map_world_dirs_to_uv_torch,
    resolve_dir_frame_mode,
)
from utils.utils_photon_px import (
    estimate_fixed_radius_auto_by_channel,
    estimate_px_batch,
)
from vis_scripts.mitsuba_scripts.render_utils import xml_to_dict
from models.distill_torch_nets import TorchDistillNetwork
from models.distill_torch_tcnn import (
    TorchDistillTCNN,
    load_tcnn_config,
)

SPHERE_RADIUS_SHELL_MULTIPLIER = 1.0 + 1e-3
LOG_PRED_MAX = 80.0


def _is_ncl_appearance_arch(student_arch: str | None) -> bool:
    return str(student_arch or "").strip().lower() in {"ncl_appearance", "paper_mlp"}

def mis_weight(pdf_a: mi.Float, pdf_b: mi.Float) -> mi.Float:
    """
    Compute the Multiple Importance Sampling (MIS) weight given the densities
    of two sampling strategies according to the power heuristic.
    """
    a2 = dr.square(pdf_a)
    b2 = dr.square(pdf_b)
    w = a2 / (a2 + b2)
    return dr.detach(dr.select(dr.isfinite(w), w, 0))


def _compute_emitter_world_sphere(
    xml_file: str,
    *,
    normalize_mode: str,
    scale: list[float],
    translate: list[float],
):
    def _shape_ids_from_xml(path: str) -> list[str]:
        tree = ET.parse(path)
        root = tree.getroot()
        shape_ids = []
        shape_counter = 0
        for child in root:
            if child.tag != "shape":
                continue
            shape_id = child.get("id")
            if shape_id is None:
                shape_id = f"shape_{shape_counter}"
                shape_counter += 1
            shape_ids.append(shape_id)
        return shape_ids

    def _first_shape_to_world(path: str):
        try:
            scene_dict = xml_to_dict(path, normalize_mode="none")
            for shape_id in _shape_ids_from_xml(path):
                shape_dict = scene_dict.get(shape_id)
                if isinstance(shape_dict, dict) and "to_world" in shape_dict:
                    return shape_dict["to_world"]
        except Exception:
            return None
        return None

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
    internal_to_world = _first_shape_to_world(xml_file)
    if internal_to_world is None:
        internal_to_world = mi.ScalarAffineTransform4f()

    norm_transform = (
        mi.ScalarAffineTransform4f.scale(float(norm_scale))
        @ mi.ScalarAffineTransform4f.translate(norm_translate.tolist())
    )
    ext_transform = (
        mi.ScalarAffineTransform4f.translate(translate_vec.tolist())
        @ mi.ScalarAffineTransform4f.scale(scale_vec.tolist())
    )
    combined = ext_transform @ norm_transform @ internal_to_world

    mat = np.array(combined.matrix, dtype=np.float32)
    center_h = np.concatenate([center_base, np.array([1.0], dtype=np.float32)], axis=0)
    center_world = (mat @ center_h)[:3]
    linear = mat[:3, :3]
    scale_factor = float(np.max(np.linalg.norm(linear, axis=0)))
    radius_world = radius_base * scale_factor
    return center_world, radius_world


def _compute_emitter_ext_norm_matrix(
    xml_file: str,
    *,
    normalize_mode: str,
    scale: list[float],
    translate: list[float],
) -> np.ndarray:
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
    return np.array(combined.matrix, dtype=np.float32)


def _load_tcnn_checkpoint(
    ckpt_path: str,
    device: torch.device,
    *,
    tcnn_config_path: str | None,
):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    meta = ckpt.get("meta", {})

    tcnn_cfg = None
    if tcnn_config_path:
        tcnn_cfg = load_tcnn_config(_resolve_path(tcnn_config_path, ckpt_path))
    else:
        meta_cfg = meta.get("tcnn_config")
        if isinstance(meta_cfg, dict):
            tcnn_cfg = meta_cfg
        elif isinstance(meta_cfg, str) and meta_cfg:
            meta_cfg_path = _resolve_path(meta_cfg, ckpt_path)
            if not meta_cfg_path or not os.path.exists(meta_cfg_path):
                raise FileNotFoundError(f"tcnn_config not found: {meta_cfg}")
            tcnn_cfg = load_tcnn_config(meta_cfg_path)

    if tcnn_cfg is None:
        raise ValueError("tcnn_config is required; pass --tcnn_config or store it in the checkpoint meta.")

    inferred_input_dim = _infer_tcnn_input_dim(tcnn_cfg)
    tcnn_input_dim_meta = meta.get("tcnn_input_dim", None)
    tcnn_input_dim_use = tcnn_input_dim_meta if tcnn_input_dim_meta is not None else inferred_input_dim
    if tcnn_input_dim_use is None:
        tcnn_input_dim_use = 7
        print(
            "[Warn] Could not infer transparency TCNN input dim from config/checkpoint; defaulting to 7."
        )
    tcnn_input_dim_use = int(tcnn_input_dim_use)

    tcnn_mode_meta = meta.get("tcnn_input_mode", "auto")
    tcnn_input_mode_use = _resolve_tcnn_input_mode(str(tcnn_mode_meta), tcnn_input_dim_use)

    net = TorchDistillTCNN(tcnn_config=tcnn_cfg, input_dim=tcnn_input_dim_use, output_dim=3)
    net.to(device).eval()
    net.load_state_dict(state_dict, strict=True)
    info = {
        "tcnn_input_mode": tcnn_input_mode_use,
        "tcnn_input_dim": tcnn_input_dim_use,
    }
    return net, meta, info


def _infer_input_dim_from_encoding_cfg(encoding_cfg: dict) -> int | None:
    if not isinstance(encoding_cfg, dict):
        return None
    if "n_dims_to_encode" in encoding_cfg:
        try:
            return int(encoding_cfg["n_dims_to_encode"])
        except Exception:
            return None

    if str(encoding_cfg.get("otype", "")).lower() != "composite":
        return None

    nested = encoding_cfg.get("nested")
    if not isinstance(nested, list) or len(nested) == 0:
        return None

    total = 0
    for child in nested:
        child_dim = _infer_input_dim_from_encoding_cfg(child)
        if child_dim is None:
            return None
        total += int(child_dim)
    return int(total) if total > 0 else None


def _infer_tcnn_input_dim(tcnn_cfg: dict) -> int | None:
    if not isinstance(tcnn_cfg, dict):
        return None
    for key in ("input_dim", "n_input_dims"):
        if key in tcnn_cfg:
            try:
                return int(tcnn_cfg[key])
            except Exception:
                pass
    encoding_cfg = tcnn_cfg.get("encoding_config", tcnn_cfg.get("encoding"))
    return _infer_input_dim_from_encoding_cfg(encoding_cfg)


def _resolve_tcnn_input_mode(tcnn_input_mode: str, tcnn_input_dim: int) -> str:
    mode = str(tcnn_input_mode).lower()
    if mode == "auto":
        if int(tcnn_input_dim) == 7:
            return "uv2"
        if int(tcnn_input_dim) == 9:
            return "xyz3"
        raise ValueError(
            f"Unsupported inferred tcnn input_dim={tcnn_input_dim}. "
            "Use --tcnn_input_mode=uv2 or --tcnn_input_mode=xyz3 and matching --tcnn_input_dim."
        )
    if mode == "uv2":
        if int(tcnn_input_dim) != 7:
            raise ValueError(f"--tcnn_input_mode=uv2 expects input_dim=7 (got {tcnn_input_dim}).")
        return mode
    if mode == "xyz3":
        if int(tcnn_input_dim) != 9:
            raise ValueError(f"--tcnn_input_mode=xyz3 expects input_dim=9 (got {tcnn_input_dim}).")
        return mode
    raise ValueError(
        f"Unsupported --tcnn_input_mode '{tcnn_input_mode}'. "
        "Expected one of {'auto', 'uv2', 'xyz3'}."
    )


def _resolve_path(path: str | None, ckpt_path: str) -> str | None:
    if path is None:
        return None
    if os.path.isabs(path) and os.path.exists(path):
        return path
    if os.path.exists(path):
        return path
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    candidate = os.path.join(ckpt_dir, path)
    if os.path.exists(candidate):
        return candidate
    repo_candidate = os.path.join(repo_root, path)
    if os.path.exists(repo_candidate):
        return repo_candidate
    repo_configs_candidate = os.path.join(repo_root, "configs", path)
    if os.path.exists(repo_configs_candidate):
        return repo_configs_candidate
    return path


def _encode_student_inputs(
    hit_pos_t: torch.Tensor,
    ray_dir_t: torch.Tensor,
    nrm_t: torch.Tensor,
    *,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    shell_center_t: torch.Tensor,
    coords_dir: str | None,
    dir_space: str,
    dir_frame_mode: str = "mesh_normal",
    tcnn_input_mode: str = "uv2",
) -> torch.Tensor:
    unit_dir = ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
    unit_nrm = nrm_t / (torch.norm(nrm_t, dim=-1, keepdim=True) + 1e-12)

    pos_norm = (hit_pos_t - bbox_min_t) / bbox_span_t
    outside_range = (pos_norm < 0.0) | (pos_norm > 1.0)
    if outside_range.any():
        bad_row = torch.nonzero(outside_range.any(dim=-1), as_tuple=False)[0, 0]
        if not getattr(_encode_student_inputs, "_warned_outside_bbox", False):
            bad_pos = hit_pos_t[bad_row].detach().cpu().numpy()
            print(
                "[Warn] Clamping out-of-bbox hit positions for student input encoding. "
                f"Example hit={bad_pos}, bbox_min={bbox_min_t.cpu().numpy()}, "
                f"bbox_span={bbox_span_t.cpu().numpy()}"
            )
            _encode_student_inputs._warned_outside_bbox = True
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
            dir_frame_mode=dir_frame_mode,
            ray_pos_shell=hit_pos_t,
            shell_center=shell_center_t,
            normal_world=unit_nrm,
        )
        normal_student = (normal_uv * 0.5) + 0.5
        dir_student = (dir_uv * 0.5) + 0.5
    elif mode == "xyz3":
        if dir_space == "local":
            local_mode = resolve_dir_frame_mode(dir_frame_mode, default="mesh_normal")
            if local_mode == "shell":
                local_y = shell_center_t - hit_pos_t
                local_y = local_y / (torch.norm(local_y, dim=-1, keepdim=True) + 1e-12)
            else:
                local_y = unit_nrm
            unit_dir = world_to_local_torch(local_y, unit_dir)
        normal_student = torch.clamp((unit_nrm * 0.5) + 0.5, 0.0, 1.0)
        dir_student = torch.clamp((unit_dir * 0.5) + 0.5, 0.0, 1.0)
    else:
        raise ValueError(
            f"Unsupported tcnn_input_mode '{tcnn_input_mode}'. "
            "Expected one of {'uv2', 'xyz3'}."
        )

    return torch.cat([pos_student, normal_student, dir_student], dim=-1)


def _encode_student_inputs_posdir(
    hit_pos_t: torch.Tensor,
    ray_dir_t: torch.Tensor,
    nrm_t: torch.Tensor,
    *,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    shell_center_t: torch.Tensor,
    dir_space: str,
    dir_frame_mode: str = "mesh_normal",
):
    unit_dir = ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
    unit_nrm = nrm_t / (torch.norm(nrm_t, dim=-1, keepdim=True) + 1e-12)
    if dir_space == "local":
        local_mode = resolve_dir_frame_mode(dir_frame_mode, default="mesh_normal")
        if local_mode == "shell":
            local_y = shell_center_t - hit_pos_t
            local_y = local_y / (torch.norm(local_y, dim=-1, keepdim=True) + 1e-12)
        else:
            local_y = unit_nrm
        unit_dir = world_to_local_torch(local_y, unit_dir)

    pos_student = (hit_pos_t - bbox_min_t) / bbox_span_t
    pos_student = torch.clamp(pos_student, 0.0, 1.0)
    dir_student = (unit_dir * 0.5) + 0.5
    dir_student = torch.clamp(dir_student, 0.0, 1.0)
    return pos_student, dir_student


def _student_log_pred(
    *,
    net: torch.nn.Module,
    student_arch: str,
    normal_conditioning_mode: str,
    hit_pos_t: torch.Tensor,
    ray_dir_t: torch.Tensor,
    nrm_t: torch.Tensor,
    bbox_min_t: torch.Tensor,
    bbox_span_t: torch.Tensor,
    shell_center_t: torch.Tensor,
    emitter_radius_t: torch.Tensor | float | None = None,
    coords_dir: str,
    dir_space: str,
    dir_frame_mode: str = "mesh_normal",
    tcnn_input_mode: str = "uv2",
) -> torch.Tensor:
    normal_conditioning_mode = str(normal_conditioning_mode).lower()
    if normal_conditioning_mode not in {"use", "constant"}:
        raise ValueError(
            f"Unsupported normal_conditioning_mode '{normal_conditioning_mode}'. "
            "Expected one of {'use', 'constant'}."
        )

    if student_arch == "tcnn":
        net_input = _encode_student_inputs(
            hit_pos_t,
            ray_dir_t,
            nrm_t,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=shell_center_t,
            coords_dir=coords_dir,
            dir_space=dir_space,
            dir_frame_mode=dir_frame_mode,
            tcnn_input_mode=tcnn_input_mode,
        )
        return net(net_input)

    if _is_ncl_appearance_arch(student_arch):
        if emitter_radius_t is None:
            raise ValueError("NCL appearance evaluation requires emitter_radius_t.")
        unit_dir = ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
        shell_radius = torch.as_tensor(emitter_radius_t, device=hit_pos_t.device, dtype=hit_pos_t.dtype)
        if shell_radius.ndim == 0:
            shell_radius = shell_radius.view(1, 1)
        elif shell_radius.ndim == 1:
            shell_radius = shell_radius.view(-1, 1)
        else:
            shell_radius = shell_radius.reshape(-1, 1)
        if shell_radius.shape[0] == 1 and hit_pos_t.shape[0] != 1:
            shell_radius = shell_radius.expand(hit_pos_t.shape[0], 1)
        elif shell_radius.shape[0] != hit_pos_t.shape[0]:
            raise ValueError(
                "NCL appearance emitter_radius_t batch mismatch: "
                f"got {shell_radius.shape[0]}, expected {hit_pos_t.shape[0]}."
            )

        unit_dir = ray_dir_t / (torch.norm(ray_dir_t, dim=-1, keepdim=True) + 1e-12)
        shell_pos_norm = (hit_pos_t - shell_center_t) / torch.clamp(shell_radius, min=1e-12)
        shell_pos_input = torch.clamp(shell_pos_norm * 0.5 + 0.5, 0.0, 1.0)
        ray_dir_input = torch.clamp(unit_dir * 0.5 + 0.5, 0.0, 1.0)
        return net(shell_pos_input, ray_dir_input)

    if student_arch == "torch_distill":
        if bool(getattr(net, "expects_normal_input", False)):
            normal_mode = str(getattr(net, "normal_input_mode", "uv2")).lower()
            if normal_mode == "xyz3":
                net_input = _encode_student_inputs(
                    hit_pos_t,
                    ray_dir_t,
                    nrm_t,
                    bbox_min_t=bbox_min_t,
                    bbox_span_t=bbox_span_t,
                    shell_center_t=shell_center_t,
                    coords_dir=coords_dir,
                    dir_space=dir_space,
                    dir_frame_mode=dir_frame_mode,
                    tcnn_input_mode="xyz3",
                )
                pos_student = net_input[:, 0:3]
                normal_student = net_input[:, 3:6]
                dir_student = net_input[:, 6:9]
                if normal_conditioning_mode == "constant":
                    normal_student = torch.full_like(normal_student, 0.5)
                return net(pos_student, dir_student, normal_student)

            if normal_mode != "uv2":
                raise ValueError(
                    f"Unsupported torch_distill normal_input_mode '{normal_mode}'. "
                    "Expected one of {'uv2', 'xyz3'}."
                )

            net_input = _encode_student_inputs(
                hit_pos_t,
                ray_dir_t,
                nrm_t,
                bbox_min_t=bbox_min_t,
                bbox_span_t=bbox_span_t,
                shell_center_t=shell_center_t,
                coords_dir=coords_dir,
                dir_space=dir_space,
                dir_frame_mode=dir_frame_mode,
                tcnn_input_mode="uv2",
            )
            pos_student = net_input[:, 0:3]
            normal_student = net_input[:, 3:5]
            dir_student = net_input[:, 5:7]
            if normal_conditioning_mode == "constant":
                normal_student = torch.full_like(normal_student, 0.5)
            return net(pos_student, dir_student, normal_student)

        pos_student, dir_student = _encode_student_inputs_posdir(
            hit_pos_t,
            ray_dir_t,
            nrm_t,
            bbox_min_t=bbox_min_t,
            bbox_span_t=bbox_span_t,
            shell_center_t=shell_center_t,
            dir_space=dir_space,
            dir_frame_mode=dir_frame_mode,
        )
        return net(pos_student, dir_student)

    raise ValueError(f"Unsupported student_arch '{student_arch}'")


def _load_distilled_checkpoint(
    ckpt_path: str,
    device: torch.device,
    *,
    tcnn_config_path: str | None,
    student_arch: str | None = None,
    tcnn_input_mode: str | None = None,
    tcnn_input_dim: int | None = None,
    encoding: str | None = None,
    n_levels: int | None = None,
    n_features: int | None = None,
    pos_octaves: int | None = None,
    dir_octaves: int | None = None,
    hidden_dim: int | None = None,
    n_layers: int | None = None,
    normal_conditioning_mode: str | None = None,
):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    meta = ckpt.get("meta", {})

    student_arch_meta = meta.get("student_arch", None)
    student_arch_resolved = student_arch
    if student_arch_resolved is None or str(student_arch_resolved).lower() in {"", "auto", "none"}:
        student_arch_resolved = student_arch_meta
    if student_arch_resolved is None:
        has_tcnn_cfg = bool(tcnn_config_path) or (meta.get("tcnn_config") is not None)
        student_arch_resolved = "tcnn" if has_tcnn_cfg else "torch_distill"
    student_arch_resolved = str(student_arch_resolved).lower()

    info = {
        "student_arch": student_arch_resolved,
        "normal_conditioning_mode": str(
            normal_conditioning_mode if normal_conditioning_mode is not None else meta.get("normal_conditioning_mode", "use")
        ).lower(),
        "tcnn_input_mode": "uv2",
        "tcnn_input_dim": None,
        "encoding": None,
    }

    if student_arch_resolved == "tcnn":
        tcnn_cfg = None
        tcnn_config_resolved = _resolve_path(tcnn_config_path, ckpt_path) if tcnn_config_path else None
        if tcnn_config_resolved:
            tcnn_cfg = load_tcnn_config(tcnn_config_resolved)
        else:
            meta_cfg = meta.get("tcnn_config")
            if isinstance(meta_cfg, dict):
                tcnn_cfg = meta_cfg
            elif isinstance(meta_cfg, str) and meta_cfg:
                meta_cfg_path = _resolve_path(meta_cfg, ckpt_path)
                if not meta_cfg_path or not os.path.exists(meta_cfg_path):
                    raise FileNotFoundError(f"tcnn_config not found: {meta_cfg}")
                tcnn_cfg = load_tcnn_config(meta_cfg_path)

        if tcnn_cfg is None:
            raise ValueError(
                "tcnn_config is required for student_arch=tcnn; "
                "pass --tcnn_config_path or store meta.tcnn_config in the checkpoint."
            )

        inferred_input_dim = _infer_tcnn_input_dim(tcnn_cfg)
        tcnn_input_dim_meta = meta.get("tcnn_input_dim", None)
        tcnn_input_dim_use = tcnn_input_dim if tcnn_input_dim is not None else tcnn_input_dim_meta
        if tcnn_input_dim_use is None:
            tcnn_input_dim_use = inferred_input_dim
        if tcnn_input_dim_use is None:
            tcnn_input_dim_use = 7
            print(
                "[Warn] Could not infer TCNN input dim from config/checkpoint; defaulting to 7."
            )
        tcnn_input_dim_use = int(tcnn_input_dim_use)

        tcnn_mode_meta = meta.get("tcnn_input_mode", "auto")
        tcnn_mode_req = tcnn_input_mode if tcnn_input_mode is not None else tcnn_mode_meta
        tcnn_input_mode_use = _resolve_tcnn_input_mode(str(tcnn_mode_req), tcnn_input_dim_use)

        net = TorchDistillTCNN(
            tcnn_config=tcnn_cfg,
            input_dim=tcnn_input_dim_use,
            output_dim=3,
        )
        net.to(device).eval()
        net.load_state_dict(state_dict, strict=True)

        info["tcnn_input_mode"] = tcnn_input_mode_use
        info["tcnn_input_dim"] = int(tcnn_input_dim_use)
        return net, meta, info

    if student_arch_resolved == "torch_distill":
        encoding_use = encoding if encoding is not None else meta.get("encoding", meta.get("encoding_type", None))
        if encoding_use is None:
            raise ValueError(
                "Missing encoding for student_arch=torch_distill. "
                "Pass --encoding or use a checkpoint with meta.encoding."
            )

        net = TorchDistillNetwork(
            encoding=str(encoding_use),
            n_levels=int(n_levels) if n_levels is not None else int(meta.get("n_levels", 8)),
            n_features=int(n_features) if n_features is not None else int(meta.get("n_features", 4)),
            pos_octaves=int(pos_octaves) if pos_octaves is not None else int(meta.get("pos_octaves", 10)),
            dir_octaves=int(dir_octaves) if dir_octaves is not None else int(meta.get("dir_octaves", 10)),
            hidden_dim=int(hidden_dim) if hidden_dim is not None else int(meta.get("hidden_dim", 512)),
            n_layers=int(n_layers) if n_layers is not None else int(meta.get("n_layers", 5)),
        )
        net.to(device).eval()
        net.load_state_dict(state_dict, strict=True)

        info["encoding"] = str(encoding_use)
        return net, meta, info

    if _is_ncl_appearance_arch(student_arch_resolved):
        raise ValueError(
            "NCL appearance checkpoints are not supported by the public PureLight release."
        )

    raise ValueError(
        f"Unsupported student_arch '{student_arch_resolved}'. "
        "Expected one of {'tcnn', 'torch_distill', 'ncl_appearance'}."
    )


def _load_drjit_distilled_checkpoint(
    ckpt_path: str,
    *,
    drjit_config_path: str | None,
    student_arch: str | None = None,
    normal_conditioning_mode: str | None = None,
    variant: str | None = None,
):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    meta = ckpt.get("meta", {})

    student_arch_meta = meta.get("student_arch", None)
    student_arch_resolved = student_arch
    if student_arch_resolved is None or str(student_arch_resolved).lower() in {"", "auto", "none"}:
        student_arch_resolved = student_arch_meta
    student_arch_resolved = str(student_arch_resolved or "").lower()
    if student_arch_resolved != "drjit":
        raise ValueError(
            f"Unsupported student_arch '{student_arch_resolved}'. "
            "Expected a Dr.Jit checkpoint with student_arch='drjit'."
        )

    drjit_config_resolved = _resolve_path(drjit_config_path, ckpt_path) if drjit_config_path else None
    if drjit_config_resolved:
        config_path_use = drjit_config_resolved
    else:
        meta_cfg = meta.get("drjit_config", None)
        if not meta_cfg:
            raise ValueError(
                "drjit_config is required for student_arch=drjit; "
                "pass --drjit_config_path or store meta.drjit_config in the checkpoint."
            )
        config_path_use = _resolve_path(str(meta_cfg), ckpt_path)
    if not config_path_use or not os.path.exists(config_path_use):
        raise FileNotFoundError(f"drjit_config not found: {config_path_use}")

    drjit_input_mode = str(meta.get("drjit_input_mode", meta.get("tcnn_input_mode", "")) or "").lower()
    if drjit_input_mode != "xyz3":
        raise ValueError(
            f"Unsupported drjit_input_mode '{drjit_input_mode}'. "
            "Dr.Jit mesh rendering v1 requires drjit_input_mode='xyz3'."
        )

    from models.distill_drjit import DrJitDistillModel

    net = DrJitDistillModel.from_config(
        config_path_use,
        variant=str(variant or mi.variant()),
        seed=0,
    )
    net.load_state_dict(state_dict, strict=True)
    net.eval()

    info = {
        "student_arch": "drjit",
        "normal_conditioning_mode": str(
            normal_conditioning_mode
            if normal_conditioning_mode is not None
            else meta.get("normal_conditioning_mode", "use")
        ).lower(),
        "tcnn_input_mode": "xyz3",
        "tcnn_input_dim": 9,
        "encoding": "drjit_hashgrid_sh",
    }
    return net, meta, info


_EPOCH_RE = re.compile(r"epoch(\d+)", re.IGNORECASE)


def _parse_epoch_from_name(name: str) -> int | None:
    match = _EPOCH_RE.search(name)
    if match:
        return int(match.group(1))
    return None


def _resolve_latest_ckpt_path(ckpt_dir: str) -> str:
    if not ckpt_dir:
        raise ValueError("Checkpoint directory is empty.")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    files = [
        os.path.join(ckpt_dir, name)
        for name in os.listdir(ckpt_dir)
        if os.path.isfile(os.path.join(ckpt_dir, name))
    ]
    if not files:
        raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")

    epoch_candidates = []
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        if ext not in {".pt", ".pth", ".ckpt"}:
            continue
        epoch = _parse_epoch_from_name(os.path.basename(path))
        if epoch is not None:
            epoch_candidates.append((epoch, os.path.getmtime(path), path))
    if epoch_candidates:
        epoch_candidates.sort(key=lambda item: (item[0], item[1]))
        return epoch_candidates[-1][2]

    files.sort(key=os.path.getmtime)
    return files[-1]


def _select_latest_by_pattern(directory: str, pattern: str) -> str:
    if not directory:
        raise ValueError("Directory is empty.")
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    candidates = glob.glob(os.path.join(directory, pattern))
    if not candidates:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    scored = []
    for path in candidates:
        epoch = _parse_epoch_from_name(os.path.basename(path))
        if epoch is None:
            epoch = -1
        scored.append((epoch, os.path.getmtime(path), path))
    scored.sort(key=lambda item: (item[0], item[1]))
    return scored[-1][2]


def _select_conditional_model(models_dict: dict) -> tuple[torch.nn.Module, dict]:
    for _, (model, cfg) in models_dict.items():
        samples_dim = int(cfg.get("samples_dim", 0))
        condition_dim = int(cfg.get("condition_dim", 0))
        if samples_dim == 2 and condition_dim in (3, 5, 6):
            return model, cfg
    for _, (model, cfg) in models_dict.items():
        if hasattr(model, "log_prob"):
            return model, cfg
    raise RuntimeError("No suitable NF model found (needs samples_dim=2 and condition_dim in {3,5,6}).")


def _load_model_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> dict:
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    return ckpt if isinstance(ckpt, dict) else {}


def _log_prob_tiled(model: torch.nn.Module, x: torch.Tensor, cond: torch.Tensor | None, tile_size: int) -> torch.Tensor:
    n = int(x.shape[0])
    if tile_size is None or tile_size <= 0:
        tile_size = n
    out = []
    for start in range(0, n, int(tile_size)):
        end = min(n, start + int(tile_size))
        with torch.no_grad():
            out.append(model.log_prob(x=x[start:end], c=None if cond is None else cond[start:end]))
    return torch.cat(out, dim=0)


def _load_L_int_from_cfg(args: CfgNamespace, device: torch.device) -> torch.Tensor:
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


def _estimate_px_batch(
    positions: np.ndarray,
    normals: np.ndarray,
    tree,
    photon_dirs: np.ndarray,
    total_photons: int,
    knn_k: int,
    search_k: int,
    use_hemisphere: bool,
    hemisphere_mask: np.ndarray | None,
    *,
    estimator_mode: str = "knn",
    fixed_radius: float | None = None,
    allow_k_eff: bool = True,
    workers: int = -1,
):
    return estimate_px_batch(
        positions=positions,
        normals=normals,
        tree=tree,
        photon_dirs=photon_dirs,
        total_photons=total_photons,
        knn_k=knn_k,
        search_k=search_k,
        use_hemisphere=use_hemisphere,
        hemisphere_mask=hemisphere_mask,
        estimator_mode=estimator_mode,
        fixed_radius=fixed_radius,
        allow_k_eff=allow_k_eff,
        workers=workers,
        return_stats=False,
    )


def _estimate_fixed_radius_auto_by_channel(
    trees: list,
    photon_positions: list[np.ndarray],
    *,
    target_neighbors: int = 100,
    sample_count: int = 8192,
    quantile: float = 0.5,
    use_hemisphere: bool = False,
    hemisphere_keep_prob: float = 0.5,
    min_radius: float = 1e-6,
    workers: int = -1,
) -> list[float]:
    return estimate_fixed_radius_auto_by_channel(
        trees=trees,
        photon_positions=photon_positions,
        target_neighbors=target_neighbors,
        sample_count=sample_count,
        quantile=quantile,
        use_hemisphere=use_hemisphere,
        hemisphere_keep_prob=hemisphere_keep_prob,
        min_radius=min_radius,
        workers=workers,
    )


def _counts_to_pdf(
    counts: torch.Tensor,
    eps: float = 1e-12,
    support_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    counts_f = counts.float()
    total = counts_f.sum(dim=(0, 1), keepdim=True)
    pdf = torch.where(total > 0, counts_f / (total + eps), torch.zeros_like(counts_f))
    height, width = counts_f.shape[:2]
    pdf = pdf * float(height * width)

    if support_mask is not None:
        mass = (pdf * support_mask).sum(dim=(0, 1), keepdim=True)
        pdf = torch.where(mass > 0, pdf / (mass + eps), pdf)

    return pdf


def _lookup_pdf_uv(uv: torch.Tensor, pdf_uv: torch.Tensor) -> torch.Tensor:
    height, width = pdf_uv.shape[:2]
    u = torch.clamp(uv[:, 0], 0.0, 1.0 - 1e-6)
    v = torch.clamp(uv[:, 1], 0.0, 1.0 - 1e-6)
    px = (u * width).long().clamp(0, width - 1)
    py = ((1.0 - v) * height).long().clamp(0, height - 1)
    return pdf_uv[py, px]


def _lookup_pdf_uv_bilinear(uv: torch.Tensor, pdf_uv: torch.Tensor) -> torch.Tensor:
    height, width = pdf_uv.shape[:2]
    u = torch.clamp(uv[:, 0], 0.0, 1.0 - 1e-6)
    v = torch.clamp(uv[:, 1], 0.0, 1.0 - 1e-6)

    x = u * width - 0.5
    y = (1.0 - v) * height - 0.5
    x = torch.clamp(x, 0.0, float(width - 1))
    y = torch.clamp(y, 0.0, float(height - 1))

    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    x1 = torch.clamp(x0 + 1, max=width - 1)
    y1 = torch.clamp(y0 + 1, max=height - 1)

    wx1 = (x - x0.float())
    wy1 = (y - y0.float())
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    v00 = pdf_uv[y0, x0]
    v10 = pdf_uv[y0, x1]
    v01 = pdf_uv[y1, x0]
    v11 = pdf_uv[y1, x1]

    return (v00 * (wx0 * wy0).unsqueeze(-1)
            + v10 * (wx1 * wy0).unsqueeze(-1)
            + v01 * (wx0 * wy1).unsqueeze(-1)
            + v11 * (wx1 * wy1).unsqueeze(-1))


def _shape_signature(shape) -> str:
    params = mi.traverse(shape)
    faces_key = "faces" if "faces" in params else "face_indices" if "face_indices" in params else None
    if faces_key is None or "vertex_positions" not in params:
        return ""
    faces = np.asarray(params[faces_key], dtype=np.int64).reshape(-1, 3)
    verts = np.asarray(params["vertex_positions"], dtype=np.float32).reshape(-1, 3)
    faces = np.ascontiguousarray(faces)
    verts = np.ascontiguousarray(verts)
    # Use a stable hash (blake2b) for mesh signatures.
    digest = hashlib.blake2b(digest_size=16)
    digest.update(faces.tobytes())
    digest.update(verts.tobytes())
    return digest.hexdigest()


def _resolve_atlas_path(
    atlas_path: str | None,
    *,
    binning_path: str,
    xml_file: str | None,
) -> str:
    if atlas_path:
        atlas_candidate = Path(atlas_path)
        if atlas_candidate.is_absolute() and atlas_candidate.exists():
            return str(atlas_candidate)

        binning_dir = Path(binning_path).parent
        for base in [binning_dir, binning_dir.parent]:
            candidate = base / atlas_candidate
            if candidate.exists():
                return str(candidate)

        if xml_file:
            xml_dir = Path(xml_file).parent
            candidate = xml_dir / atlas_candidate
            if candidate.exists():
                return str(candidate)

    if xml_file:
        xml_dir = Path(xml_file).parent
        default_path = xml_dir / "uv_data_all" / "atlas.npz"
        if default_path.exists():
            return str(default_path)

    raise FileNotFoundError("Atlas file not found; provide atlas_path or ensure default atlas exists.")


def find_emitter_by_id(scene: mi.Scene, target_id: str) -> mi.Emitter:
    for e in scene.emitters():          # Python list of emitter objects
        if hasattr(e, "id") and e.id() == target_id:
            return e
    raise RuntimeError(f"Emitter id '{target_id}' not found. Available: {[x.id() for x in scene.emitters()]}")
