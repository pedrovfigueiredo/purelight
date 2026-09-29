import torch
import math
import mitsuba as mi
import drjit as dr
import gc
import numpy as np
import time
from tqdm import tqdm
import xml.etree.ElementTree as ET
from pathlib import Path
import os
import sys

repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from utils.utils import (
    bounding_sphere_from_vertices,
    load_mitsuba_scene_with_integrator_fallback,
    save_exr,
)


def _compute_crop_splits(W: int, H: int, n_crops_per_batch: int):
    n = max(int(n_crops_per_batch), 1)
    grid = max(1, math.ceil(math.sqrt(n)))
    w = max(math.ceil(W / grid), 1)
    h = max(math.ceil(H / grid), 1)
    H_ = grid
    W_ = grid
    return grid * grid, w, h, H_, W_


def _env_flag(name: str) -> bool:
    val = str(os.environ.get(name, "")).strip().lower()
    return val in {"1", "true", "yes", "y", "on"}


def _env_int(name: str) -> int | None:
    val = str(os.environ.get(name, "")).strip()
    if not val:
        return None
    try:
        out = int(val)
    except ValueError:
        print(f"[Render][Warn] Ignoring {name}={val!r}; expected an integer.")
        return None
    return out if out > 0 else None


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cuda_error_out_of_memory" in msg
    )


def _cleanup_render_memory(*, flush_kernel_cache: bool) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(dr, "sync_thread"):
        dr.sync_thread()
    if hasattr(dr, "flush_malloc_cache"):
        dr.flush_malloc_cache()
    if flush_kernel_cache:
        dr.flush_kernel_cache()
        if hasattr(dr, "sync_thread"):
            dr.sync_thread()


def _resolve_render_batch_schedule(total_spp: int, batch_spp: int) -> list[int]:
    total_spp = int(total_spp)
    batch_spp = int(batch_spp)
    if total_spp < 0:
        raise ValueError("total_spp must be >= 0")
    if batch_spp <= 0:
        raise ValueError("batch_spp must be > 0")
    if total_spp == 0:
        return []

    full_batches, remainder = divmod(total_spp, batch_spp)
    schedule = [batch_spp] * full_batches
    if remainder > 0:
        schedule.append(remainder)
    if not schedule:
        schedule.append(total_spp)
    return schedule


def _next_square_crop_count(n_crops_per_batch: int) -> int:
    grid = max(1, math.ceil(math.sqrt(max(int(n_crops_per_batch), 1))))
    return int((grid + 1) * (grid + 1))


def _scene_output_shape(scene) -> tuple[int, int, int]:
    sensor = scene.sensors()[0]
    sensor_param = mi.traverse(sensor)
    width, height = sensor_param["film.size"]
    return int(height), int(width), 3


def _parse_xml_float_values(value: str | None, *, element_tag: str, property_name: str | None) -> list[float]:
    raw = "" if value is None else str(value)
    tokens = [token for token in raw.replace(",", " ").split() if token]
    if not tokens:
        raise ValueError(f"Empty numeric value for <{element_tag} name={property_name!r}>.")
    return [float(token) for token in tokens]


def _normalize_rgb_values(values: list[float]) -> list[float]:
    if len(values) == 1:
        return [values[0]] * 3
    return values


def _prepare_render_array(image: np.ndarray, *, label: str, quiet: bool) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim == 3 and image.shape[-1] > 3:
        image = image[..., :3]
    if image.ndim == 3 and image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)

    bad_mask = ~np.isfinite(image)
    bad_count = int(np.count_nonzero(bad_mask))
    if bad_count:
        if not quiet:
            total = int(image.size)
            pct = 100.0 * bad_count / max(total, 1)
            print(
                f"[Render][warn] {bad_count}/{total} ({pct:.3f}%) non-finite value(s) "
                f"in {label}; zeroing."
            )
        image = np.where(bad_mask, np.float32(0.0), image)
    return image


def fibonacci_sphere(n_samples):
    """
    Generate uniformly distributed points on a unit sphere using the Fibonacci spiral method.
    
    Args:
        n_samples: Number of points to generate
        
    Returns:
        List of [x, y, z] positions on the unit sphere
    """
    if n_samples <= 0:
        return []
    if n_samples == 1:
        return [[0.0, 1.0, 0.0]]
    points = []
    phi = np.pi * (3.0 - np.sqrt(5.0))  # golden angle in radians
    
    for i in range(n_samples):
        y = 1 - (i / float(n_samples - 1)) * 2  # y goes from 1 to -1
        radius = np.sqrt(1 - y * y)  # radius at y
        
        theta = phi * i  # golden angle increment
        
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        
        points.append([float(x), float(y), float(z)])
    
    return points


def batched_render(
    scene,
    spp,
    seed,
    integrator=None,
    device=None,
    n_crops_per_batch: int = 1,
    quiet: bool = False,
    timing_state: dict | None = None,
):
    """
    Render a scene in batches to avoid memory issues.
    
    Args:
        scene: Mitsuba scene to render
        spp: Samples per pixel
        seed: Random seed for rendering
        integrator: Optional integrator to use (if None, uses scene's integrator)
        device: PyTorch device (default: cuda)
        quiet: Disable tqdm/progress output when True.
    
    Returns:
        tuple: (rendered image as numpy array, updated seed)
    """
    batch_seed = int(seed)
    sensor = scene.sensors()[0]
    sensor_param = mi.traverse(sensor)
    W, H = sensor_param['film.size']
    img = None
    gpu_accumulate = os.environ.get("LUMINAIRE_GPU_ACCUMULATE", "1") != "0"

    forced_crop_width = _env_int("LUMINAIRE_DEBUG_IS_FORCE_WIDTH")
    if forced_crop_width is not None:
        w = min(int(forced_crop_width), int(W))
        h = min(int(forced_crop_width), int(H))
        H_ = math.ceil(H * 1.0 / h)
        W_ = math.ceil(W * 1.0 / w)
        if not quiet:
            print(
                "[Render][Debug] LUMINAIRE_DEBUG_IS_FORCE_WIDTH="
                f"{forced_crop_width}; using crop_size~{w}x{h}"
            )
    else:
        _, w, h, H_, W_ = _compute_crop_splits(W, H, n_crops_per_batch)
    
    # Uniform crop shape across all tiles -> same wavefront width every
    # call -> Dr.Jit kernel cache hits after the first crop. Last-row/col
    # tiles are shifted back so the rendered region stays exactly (w, h);
    # the intended output region is sliced out of the result after render.
    cw = min(int(w), int(W))
    ch = min(int(h), int(H))
    for inds in tqdm(range(H_ * W_), desc="Rendering crops", position=1, leave=False, disable=quiet):
        i = inds // W_
        j = inds % W_
        w0, w1 = w * j, min(w * j + w, W)
        h0, h1 = h * i, min(h * i + h, H)

        render_w0 = min(w0, W - cw)
        render_h0 = min(h0, H - ch)
        sensor_param['film.crop_size'] = [cw, ch]
        sensor_param['film.crop_offset'] = [render_w0, render_h0]
        sensor_param.update()
        crop_start = time.perf_counter() if timing_state is not None else None
        if integrator is not None:
            img_ = mi.render(scene, integrator=integrator, spp=spp, seed=batch_seed)
        else:
            img_ = mi.render(scene, spp=spp, seed=batch_seed)
        
        # Slice intended region out of the uniform-shape rendered crop.
        src_w0 = w0 - render_w0
        src_h0 = h0 - render_h0
        src_w1 = src_w0 + (w1 - w0)
        src_h1 = src_h0 + (h1 - h0)

        if gpu_accumulate:
            img_t = img_.torch().detach()
            if img_t.ndim == 2:
                img_t = img_t.unsqueeze(-1)
            if img_t.ndim == 3 and img_t.shape[-1] > 3:
                img_t = img_t[..., :3]
            if img_t.ndim == 3 and img_t.shape[-1] == 1:
                img_t = img_t.expand(img_t.shape[0], img_t.shape[1], 3)
            if img is None:
                img = torch.zeros((H, W, 3), device=img_t.device, dtype=img_t.dtype)
            img[h0:h1, w0:w1] = img_t[src_h0:src_h1, src_w0:src_w1]
        else:
            img_np = _prepare_render_array(
                img_.torch().detach().cpu().numpy(),
                label=f"crop ({w0}:{w1}, {h0}:{h1})",
                quiet=quiet,
            )
            img_t = torch.from_numpy(img_np)
            if img is None:
                img = torch.zeros((H, W, 3), device=torch.device("cpu"), dtype=img_t.dtype)
            img[h0:h1, w0:w1] = img_t[src_h0:src_h1, src_w0:src_w1]

        if timing_state is not None and crop_start is not None:
            timing_state["crop_count"] = int(timing_state.get("crop_count", 0)) + 1
            timing_state["crop_seconds"] = float(timing_state.get("crop_seconds", 0.0)) + (
                time.perf_counter() - crop_start
            )

        del img_, img_t
        if not gpu_accumulate:
            del img_np
    if gpu_accumulate:
        bad = ~torch.isfinite(img)
        bad_count = int(bad.sum().item())
        if bad_count and not quiet:
            total = int(img.numel())
            pct = 100.0 * bad_count / max(total, 1)
            print(
                f"[Render][warn] {bad_count}/{total} ({pct:.3f}%) non-finite "
                f"output value(s); zeroing."
            )
        if bad_count:
            img = torch.where(bad, torch.zeros((), device=img.device, dtype=img.dtype), img)
        return img.detach().cpu().numpy(), batch_seed + 1

    return img.numpy(), batch_seed + 1

def render(
    scene,
    total_spp,
    batch_spp,
    seed,
    integrator=None,
    device=None,
    intermediate_out_dir=None,
    quiet=False,
    n_crops_per_batch: int | None = None,
    prewarm: bool = False,
    return_stats: bool = False,
):
    """
    Render a scene with a specified total number of samples per pixel (spp),
    accumulating results in batches.
    
    Args:
        scene: Mitsuba scene to render
        total_spp: Total samples per pixel
        batch_spp: Samples per pixel per batch
        seed: Random seed for rendering
        integrator: Optional integrator to use (if None, uses scene's integrator)
        device: PyTorch device (default: cuda)
    
    Returns:
        Rendered image, or `(image, stats)` when `return_stats=True`.
    """
    batch_schedule = _resolve_render_batch_schedule(total_spp, batch_spp)
    image_accumulated = None
    accumulated_spp = 0
    timing_state = (
        {"crop_count": 0, "crop_seconds": 0.0, "batch_count": 0, "batch_seconds": 0.0}
        if _env_flag("LUMINAIRE_TIMING_SUMMARY")
        else None
    )

    if not quiet:
        if batch_schedule:
            print(
                f"Rendering {int(total_spp)} spp in {len(batch_schedule)} batches "
                f"(max batch {int(batch_spp)} spp)"
            )
        else:
            print("Rendering 0 spp; returning a zero image.")

    explicit_n_crops = None if n_crops_per_batch is None else max(int(n_crops_per_batch), 1)
    if not quiet:
        if explicit_n_crops is None:
            print("[Render] n_crops_per_batch=default (1 spp/crop)")
        else:
            print(f"[Render] n_crops_per_batch={explicit_n_crops}")

    if prewarm and batch_schedule:
        prewarm_n_crops = explicit_n_crops if explicit_n_crops is not None else int(batch_schedule[0])
        if not quiet:
            print(
                f"[Render] Prewarming kernels with spp={int(batch_schedule[0])} "
                f"and n_crops_per_batch={int(prewarm_n_crops)} before the main render."
            )
        img_warmup, _ = batched_render(
            scene=scene,
            spp=int(batch_schedule[0]),
            seed=int(seed),
            integrator=integrator,
            device=device,
            n_crops_per_batch=int(prewarm_n_crops),
            quiet=quiet,
            timing_state=None,
        )
        del img_warmup
        _cleanup_render_memory(flush_kernel_cache=False)

    explicit_retry_used = False
    used_n_crops: list[int] = []

    for batch_idx, batch_spp_i in enumerate(
        tqdm(batch_schedule, desc="Rendering batches", position=0, disable=quiet)
    ):
        batch_n_crops = explicit_n_crops if explicit_n_crops is not None else int(batch_spp_i)
        batch_n_crops = max(int(batch_n_crops), 1)
        batch_weight = np.float32(batch_spp_i)
        batch_start = time.perf_counter() if timing_state is not None else None
        try:
            img_batch, seed = batched_render(
                scene,
                batch_spp_i,
                seed,
                integrator=integrator,
                device=device,
                n_crops_per_batch=int(batch_n_crops),
                quiet=quiet,
                timing_state=timing_state,
            )
        except Exception as exc:
            if explicit_retry_used or (not _is_cuda_oom(exc)):
                raise
            explicit_retry_used = True
            retry_n_crops = _next_square_crop_count(int(batch_n_crops))
            if not quiet:
                mode_label = "default" if explicit_n_crops is None else "explicit"
                print(
                    f"[Render] CUDA OOM with {mode_label} n_crops_per_batch="
                    f"{int(batch_n_crops)}; retrying once with {retry_n_crops}."
                )
            _cleanup_render_memory(flush_kernel_cache=True)
            batch_n_crops = retry_n_crops
            img_batch, seed = batched_render(
                scene,
                batch_spp_i,
                seed,
                integrator=integrator,
                device=device,
                n_crops_per_batch=int(batch_n_crops),
                quiet=quiet,
                timing_state=timing_state,
            )
        used_n_crops.append(int(batch_n_crops))
        if timing_state is not None and batch_start is not None:
            timing_state["batch_count"] = int(timing_state.get("batch_count", 0)) + 1
            timing_state["batch_seconds"] = float(timing_state.get("batch_seconds", 0.0)) + (
                time.perf_counter() - batch_start
            )

        if image_accumulated is None:
            image_accumulated = img_batch * batch_weight
        else:
            image_accumulated += img_batch * batch_weight
        accumulated_spp += int(batch_spp_i)

        if intermediate_out_dir is not None:
            img_tmp = image_accumulated / np.float32(accumulated_spp)
            n_spp_i = int(accumulated_spp)
            out_file = intermediate_out_dir / f'learned_emitter_out_{n_spp_i}spp.exr'
            img_tmp_save = img_tmp
            if img_tmp_save.ndim == 3 and img_tmp_save.shape[-1] > 3:
                img_tmp_save = img_tmp_save[..., :3]
            elif img_tmp_save.ndim == 2:
                img_tmp_save = np.repeat(img_tmp_save[..., None], 3, axis=-1)
            elif img_tmp_save.ndim == 3 and img_tmp_save.shape[-1] == 1:
                img_tmp_save = np.repeat(img_tmp_save, 3, axis=-1)
            save_exr(str(out_file), img_tmp_save, flip_y=False)
            if not quiet:
                print(f"Saved intermediate result at {n_spp_i} spp to {out_file}")

    if timing_state is not None and (not quiet):
        crop_count = int(timing_state.get("crop_count", 0))
        crop_seconds = float(timing_state.get("crop_seconds", 0.0))
        batch_count = int(timing_state.get("batch_count", 0))
        batch_seconds = float(timing_state.get("batch_seconds", 0.0))
        crop_avg_ms = (1000.0 * crop_seconds / crop_count) if crop_count > 0 else 0.0
        batch_avg_ms = (1000.0 * batch_seconds / batch_count) if batch_count > 0 else 0.0
        print(
            "[Timing] render: "
            f"batches={batch_count}, batch_total_s={batch_seconds:.3f}, batch_avg_ms={batch_avg_ms:.3f}; "
            f"crops={crop_count}, crop_total_s={crop_seconds:.3f}, crop_avg_ms={crop_avg_ms:.3f}"
        )

    if image_accumulated is None:
        image_accumulated = np.zeros(_scene_output_shape(scene), dtype=np.float32)
    elif accumulated_spp > 0:
        image_accumulated /= np.float32(accumulated_spp)

    if not return_stats:
        return image_accumulated

    stats = {
        "actual_spp": int(accumulated_spp),
        "batch_spp_schedule": [int(v) for v in batch_schedule],
        "n_crops_per_batch": (
            int(used_n_crops[0])
            if used_n_crops and len(set(used_n_crops)) == 1
            else [int(v) for v in used_n_crops]
        ),
        "final_seed": int(seed),
    }
    return image_accumulated, stats


def create_learned_emitter(
    center,
    radius,
    cfg_uncond_path=None,
    cfg_cond_path=None,
    *,
    distilled_yaml_path=None,
    distilled_ckpt_path=None,
    disable_indirect_eval=False,
    batch_buckets=None,
):
    emitter_dict = {
        "type": "learned_network",
        "center": center,
        "radius": radius,
        "disable_indirect_eval": disable_indirect_eval,
    }
    if cfg_uncond_path is not None:
        emitter_dict["cfg_uncond_path"] = cfg_uncond_path
    if cfg_cond_path is not None:
        emitter_dict["cfg_cond_path"] = cfg_cond_path
    if distilled_yaml_path is not None:
        emitter_dict["distilled_yaml_path"] = distilled_yaml_path
    if distilled_ckpt_path is not None:
        emitter_dict["distilled_ckpt_path"] = distilled_ckpt_path
    if batch_buckets is not None:
        if isinstance(batch_buckets, (list, tuple)):
            emitter_dict["batch_buckets"] = ",".join(str(v) for v in batch_buckets)
        else:
            emitter_dict["batch_buckets"] = batch_buckets

    return {
        "type": "sphere",
        "center": center,
        "radius": radius,
        "emitter": {
            **emitter_dict
        }
    }

def setup_dummy_emitter(scene):
    dummy_area_emitter_dict = {
        "type": "area",
        "radiance": {
            "type": "rgb",
            "value": [17, 12, 4]
        }
    }
    dummy_emitter = mi.load_dict(dummy_area_emitter_dict)

    # Ensure the shape is passed down to the nested area light
    if hasattr(scene.emitters()[0], 'prepare'):
        print("Setting emitter shape")
        scene.emitters()[0].prepare(dummy_emitter)
    else:
        raise RuntimeError("Emitter does not support 'prepare' method to set shape.")


def xml_to_dict(
    xml_path,
    to_world_transform=None,
    radiance_scale=1.0,
    normalize_mode: str = "bbox_max_extent",
    include_defaults: bool = False,
    preserve_color_space: bool = False,
    include_xml_metadata: bool = False,
):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    xml_dir = Path(xml_path).parent.resolve()
    id_registry = {}
    defaults_registry = {}
    defaults_list = []

    canonical_name_map = {
        "toWorld": "to_world",
        "sampleCount": "sample_count",
        "fileFormat": "file_format",
        "pixelFormat": "pixel_format",
        "fovAxis": "fov_axis",
        "nearClip": "near_clip",
        "farClip": "far_clip",
        "maxDepth": "max_depth",
        "rrDepth": "rr_depth",
        "directSamples": "direct_samples",
        "glossySamples": "glossy_samples",
        "hideEmitters": "hide_emitters",
        "componentFormat": "component_format",
        "attachLog": "attach_log",
        "highQualityEdges": "high_quality_edges",
        "faceNormals": "face_normals",
        "strictNormals": "strict_normals",
        "filterType": "filter_type",
        "diffuseReflectance": "diffuse_reflectance",
        "specularReflectance": "specular_reflectance",
        "specularTransmittance": "specular_transmittance",
        "intIOR": "int_ior",
        "intEta": "int_ior",
        "extIOR": "ext_ior",
        "extEta": "ext_ior",
    }

    for child in root:
        if child.tag != "default":
            continue
        name = child.get("name")
        value = child.get("value")
        if name:
            defaults_registry[name] = value
            if include_defaults:
                defaults_list.append({"name": name, "value": value})

    def resolve_default(value):
        if value is None:
            return None
        if isinstance(value, str) and value.startswith("$"):
            return defaults_registry.get(value[1:], value)
        return value

    def canonicalize_name(name):
        if name is None:
            return None
        return canonical_name_map.get(name, name)

    def strip_internal_metadata(value):
        if isinstance(value, dict):
            cleaned = {}
            for key, item in value.items():
                if str(key).startswith("__"):
                    continue
                cleaned[key] = strip_internal_metadata(item)
            return cleaned
        if isinstance(value, list):
            return [strip_internal_metadata(item) for item in value]
        return value

    def parse_element(elem):
        elem_type = resolve_default(elem.get("type"))
        result = {}
        if elem_type is not None:
            result["type"] = elem_type
        if include_xml_metadata:
            result["__xml_tag__"] = elem.tag
        if elem.get("id"): result["id"] = elem.get("id")
        for child in elem:
            tag = child.tag
            if tag == "string":
                name = canonicalize_name(child.get("name"))
                value = resolve_default(child.get("value"))
                if name == "filename" and value:
                    value_path = Path(value)
                    if not value_path.is_absolute(): value = str(xml_dir / value)
                result[name] = value
            elif tag == "float":
                result[canonicalize_name(child.get("name"))] = float(resolve_default(child.get("value")))
            elif tag == "integer":
                result[canonicalize_name(child.get("name"))] = int(resolve_default(child.get("value")))
            elif tag == "boolean":
                result[canonicalize_name(child.get("name"))] = resolve_default(child.get("value")).lower() == "true"
            elif tag == "ref":
                name = canonicalize_name(child.get("name"))
                if not name:
                    if elem.tag == "shape" and elem.get("type") == "instance":
                        name = "ref"
                    elif elem.tag == "shape":
                        name = "bsdf"
                    else:
                        name = "ref"
                result[name] = {"type": "ref", "id": child.get("id")}
            elif tag == "rgb":
                name = canonicalize_name(child.get("name"))
                value = resolve_default(child.get("value"))
                rgb_values = _normalize_rgb_values(
                    _parse_xml_float_values(value, element_tag=tag, property_name=name)
                )
                rgb_values = [v * radiance_scale for v in rgb_values]
                result[name] = {"type": "rgb", "value": rgb_values}
            elif tag == "srgb":
                name = canonicalize_name(child.get("name"))
                value = resolve_default(child.get("value"))
                rgb_values = _normalize_rgb_values(
                    _parse_xml_float_values(value, element_tag=tag, property_name=name)
                )
                result[name] = {
                    "type": "srgb" if preserve_color_space else "rgb",
                    "value": rgb_values,
                }
            elif tag in ("point", "vector"):
                name = canonicalize_name(child.get("name"))
                point_vec = [float(resolve_default(child.get(k, 0.0))) for k in "xyz"]
                result[name] = point_vec
            elif tag == "transform":
                name = canonicalize_name(resolve_default(child.get("name", "to_world")))
                transform = mi.ScalarTransform4f()
                for transform_child in child:
                    if transform_child.tag == "lookat":
                        origin = [float(x.strip()) for x in resolve_default(transform_child.get("origin")).replace(",", " ").split()]
                        target = [float(x.strip()) for x in resolve_default(transform_child.get("target")).replace(",", " ").split()]
                        up = [float(x.strip()) for x in resolve_default(transform_child.get("up")).replace(",", " ").split()]
                        transform = mi.ScalarTransform4f.look_at(origin=origin, target=target, up=up)
                    elif transform_child.tag == "scale":
                        if "value" in transform_child.attrib:
                            scale_val = float(resolve_default(transform_child.get("value")))
                            transform = mi.ScalarTransform4f.scale([scale_val]*3) @ transform
                        else:
                            scale_vec = [float(transform_child.get(k, 1.0)) for k in "xyz"]
                            transform = mi.ScalarTransform4f.scale(scale_vec) @ transform
                    elif transform_child.tag == "translate":
                        translate_vec = [float(transform_child.get(k, 0.0)) for k in "xyz"]
                        transform = mi.ScalarTransform4f.translate(translate_vec) @ transform
                    elif transform_child.tag == "rotate":
                        angle = float(transform_child.get("angle", 0.0))
                        axis = [float(transform_child.get(k, 0.0)) for k in "xyz"]
                        transform = mi.ScalarTransform4f.rotate(axis=axis, angle=angle) @ transform
                    elif transform_child.tag == "matrix":
                        raw = resolve_default(transform_child.get("value", ""))
                        values = [float(x) for x in raw.replace(",", " ").split() if x]
                        if len(values) != 16:
                            raise ValueError(f"Expected 16 values for matrix transform, got {len(values)}")
                        matrix = np.array(values, dtype=np.float32).reshape(4, 4)
                        transform = mi.ScalarTransform4f(matrix) @ transform
                result[name] = transform
            elif tag in ["shape", "bsdf", "emitter", "sensor", "integrator", "sampler", "film", "texture", "rfilter"]:
                nested = parse_element(child)
                if child.get("name"):
                    result[canonicalize_name(child.get("name"))] = nested
                else:
                    existing = result.get(tag)
                    if existing is None:
                        result[tag] = nested
                    else:
                        index = 0
                        while f"{tag}_{index}" in result:
                            index += 1
                        if tag in result:
                            result[f"{tag}_{index}"] = result.pop(tag)
                            index += 1
                        result[f"{tag}_{index}"] = nested
        if elem.tag == "bsdf":
            if "id" not in result and result.get("type") in {"bumpmap", "normalmap"}:
                nested = result.get("bsdf")
                if isinstance(nested, dict) and nested.get("id"):
                    result["id"] = nested.get("id")
                    nested.pop("id", None)
            elem_id = result.get("id")
            if elem_id and elem_id not in id_registry:
                id_registry[elem_id] = result
        return result
    
    scene_dict = {}
    shape_dicts = []
    shape_counter = 0
    for child in root:
        if child.tag == "default":
            continue
        if child.tag == "shape":
            shape_id = child.get("id")
            if shape_id is None:
                shape_id = f"shape_{shape_counter}"
                shape_counter += 1
            shape_dicts.append((shape_id, parse_element(child)))
        elif child.tag in ["integrator", "sensor", "emitter", "bsdf"]:
            parsed = parse_element(child)
            key = child.get("id")
            if key is None:
                key = parsed.get("id", child.tag)
            scene_dict[key] = parsed
        else:
            scene_dict[child.tag] = parse_element(child)
    if include_defaults and defaults_list:
        scene_dict["__defaults__"] = defaults_list
            
    normalization_transform = None
    if normalize_mode != "none" and shape_dicts:
        # When computing normalization, we may temporarily load individual shapes
        # to query their bounding boxes. Those shapes can reference arbitrary BSDFs
        # (e.g., twosided, principled, roughplastic, etc.) via <ref id="...">.
        # Keep the full set of non-shape scene nodes so references resolve.
        support_dict = {
            shape_id: shape_dict
            for shape_id, shape_dict in shape_dicts
            if str(shape_dict.get("type", "") or "") == "shapegroup"
        }
        temp_shapes = []
        for shape_id, shape_dict in shape_dicts:
            try:
                temp_scene_dict = {**support_dict}
                bbox_dict = {
                    k: v
                    for k, v in shape_dict.items()
                    if k != "emitter" and k != "bsdf" and not str(k).startswith("bsdf_")
                }
                temp_scene_dict[shape_id] = bbox_dict
                temp_scene = mi.load_dict(strip_internal_metadata(temp_scene_dict))
                for shape in temp_scene.shapes():
                    temp_shapes.append(shape)
                    break
            except Exception as e:
                print(f"Warning: Could not load shape {shape_id}: {e}")
        
        if normalize_mode == "bbox_max_extent" and temp_shapes:
            bbox = mi.ScalarBoundingBox3f()
            for shape in temp_shapes: bbox.expand(shape.bbox())
            center, extents = bbox.center(), bbox.extents()
            max_extent = max(extents.x, extents.y, extents.z)
            if max_extent > 0:
                normalization_transform = mi.ScalarAffineTransform4f.scale(2.0/max_extent) @ mi.ScalarAffineTransform4f.translate([-float(c) for c in center])
        elif normalize_mode == "sphere_vertices":
            center_np, radius = bounding_sphere_from_vertices(xml_path)
            if float(radius) > 0:
                normalization_transform = mi.ScalarAffineTransform4f.scale(1.0/float(radius)) @ mi.ScalarAffineTransform4f.translate([-float(c) for c in center_np])

    for shape_id, shape_dict in shape_dicts:
        final = shape_dict.get("to_world")
        if normalization_transform: final = normalization_transform @ (final if final else mi.ScalarTransform4f())
        elif not final and normalization_transform: final = normalization_transform
        if to_world_transform: final = to_world_transform @ (final if final else mi.ScalarTransform4f())
        elif not final and to_world_transform: final = to_world_transform
        if final: shape_dict["to_world"] = final
        scene_dict[shape_id] = shape_dict
    for elem_id, elem_dict in id_registry.items():
        if elem_id not in scene_dict:
            scene_dict[elem_id] = elem_dict
    return scene_dict


def max_distance_to_scene(scene, center, *, num_samples: int = 100000) -> float:
    center_np = np.asarray(center, dtype=np.float32).reshape(3)
    max_dist = 0.0
    have_points = False

    for shape in scene.shapes():
        params = mi.traverse(shape)
        if "vertex_positions" in params:
            vertices = np.array(params["vertex_positions"]).reshape(-1, 3)
            if vertices.size == 0:
                continue
            dists = np.linalg.norm(vertices - center_np[None, :], axis=1)
            max_dist = max(max_dist, float(np.max(dists)))
            have_points = True
        else:
            bbox = shape.bbox()
            min_pt = np.array([float(bbox.min.x), float(bbox.min.y), float(bbox.min.z)], dtype=np.float32)
            max_pt = np.array([float(bbox.max.x), float(bbox.max.y), float(bbox.max.z)], dtype=np.float32)
            points = np.array(
                [
                    [x, y, z]
                    for x in (min_pt[0], max_pt[0])
                    for y in (min_pt[1], max_pt[1])
                    for z in (min_pt[2], max_pt[2])
                ],
                dtype=np.float32,
            )
            if points.size == 0:
                continue
            dists = np.linalg.norm(points - center_np[None, :], axis=1)
            max_dist = max(max_dist, float(np.max(dists)))
            have_points = True

    if not have_points:
        raise ValueError("No valid points found to compute scene max distance.")
    return max_dist


def compute_emitter_max_distance_ratio(
    scene,
    emitter_xml_path: str,
    *,
    translate=None,
    scale=None,
    normalize_mode: str = "none",
    num_samples: int = 100000,
) -> tuple[float, float, float]:
    if translate is None:
        translate = [0.0, 0.0, 0.0]
    if scale is None:
        scale = [1.0, 1.0, 1.0]

    lum_center_base, lum_radius_base = bounding_sphere_from_vertices(emitter_xml_path)
    if float(lum_radius_base) <= 0:
        raise ValueError(f"Invalid luminaire bounding sphere radius for {emitter_xml_path}")
    lum_center_base = np.asarray(lum_center_base, dtype=np.float32).reshape(3)

    norm_scale = 1.0
    norm_translate = np.zeros(3, dtype=np.float32)
    if normalize_mode == "sphere_vertices":
        norm_scale = 1.0 / float(lum_radius_base)
        norm_translate = -lum_center_base
    elif normalize_mode == "bbox_max_extent":
        emitter_scene = load_mitsuba_scene_with_integrator_fallback(emitter_xml_path)
        bbox = emitter_scene.bbox()
        ext = bbox.extents()
        max_extent = max(float(ext.x), float(ext.y), float(ext.z))
        if max_extent <= 0:
            raise ValueError(f"Invalid bbox extent for xml_file={emitter_xml_path}")
        norm_scale = 2.0 / max_extent
        norm_translate = -np.array(
            [float(bbox.center().x), float(bbox.center().y), float(bbox.center().z)],
            dtype=np.float32,
        )

    lum_center_norm = norm_scale * (lum_center_base + norm_translate)
    lum_radius_norm = float(lum_radius_base) * norm_scale

    scale_vec = np.asarray(scale, dtype=np.float32).reshape(3)
    translate_vec = np.asarray(translate, dtype=np.float32).reshape(3)
    lum_center_world = lum_center_norm * scale_vec + translate_vec
    lum_radius_world = lum_radius_norm * float(np.max(np.abs(scale_vec)))
    emitter_diameter = float(lum_radius_world) * 2.0

    max_distance = max_distance_to_scene(scene, lum_center_world, num_samples=num_samples)
    ratio = max_distance / emitter_diameter
    return ratio, float(lum_radius_world), float(max_distance)
