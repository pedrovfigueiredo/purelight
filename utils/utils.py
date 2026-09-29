import numpy as np
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from utils.transform_jacobians import cartesian_to_octahedral_normalized_pos_K, disk_lambert_to_cartesian_K, disk_orthographic_to_cartesian_K, spherical_normalized_to_cartesian_K
from utils.transform_jacobians_torch import cartesian_to_octahedral_normalized_pos_K_torch, cartesian_to_spherical_pos_K_torch, disk_lambert_to_cartesian_K_torch, disk_orthographic_to_cartesian_K_torch, spherical_normalized_to_cartesian_K_torch
from utils.transforms import cartesian_to_disk_lambert, cartesian_to_hemisphere_normalized, cartesian_to_octahedral_normalized, cartesian_to_spherical_normalized, world_to_local, cartesian_to_disk_orthographic
from utils.transforms_torch import cartesian_to_disk_lambert_torch, cartesian_to_hemisphere_normalized_torch, cartesian_to_octahedral_normalized_torch, cartesian_to_spherical_normalized_torch, cartesian_to_spherical_smooth_normalized_torch, octahedral_to_cartesian_torch, world_to_local_torch, cartesian_to_disk_orthographic_torch
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import h5py

try:
    from utils.transforms import spherical_normalized_to_cartesian, cartesian_to_spherical_smooth_normalized, spherical_normalized_to_cartesian_torch
except ImportError:
    from transforms import spherical_normalized_to_cartesian, cartesian_to_spherical_smooth_normalized, spherical_normalized_to_cartesian_torch
    pass


ONLINE_SAMPLE_SCHEME_REJECTION = "rejection_sampling"
ONLINE_SAMPLE_SCHEME_THP_WEIGHTED = "thp_weighted"
ONLINE_SAMPLE_SCHEMES = {
    ONLINE_SAMPLE_SCHEME_REJECTION,
    ONLINE_SAMPLE_SCHEME_THP_WEIGHTED,
}


def resolve_online_sample_scheme(value=None) -> str:
    """Normalize online sample generation scheme from YAML/CLI."""
    if value is None:
        return ONLINE_SAMPLE_SCHEME_REJECTION
    mode = str(value).strip().lower()
    if not mode:
        return ONLINE_SAMPLE_SCHEME_REJECTION
    if mode not in ONLINE_SAMPLE_SCHEMES:
        raise ValueError(
            "online_sample_scheme must be one of "
            f"{sorted(ONLINE_SAMPLE_SCHEMES)}; got '{value}'."
        )
    return mode


def compute_ray_bbox_intersection(ray_origin, ray_direction, bbox_min, bbox_max):
    inv_dir = np.divide(1.0, ray_direction, out=np.zeros_like(ray_direction), where=(ray_direction != 0))
    t0 = (bbox_min - ray_origin) * inv_dir
    t1 = (bbox_max - ray_origin) * inv_dir
    
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    
    # Get the overall tmin and tmax for each ray
    tmin_final = np.max(tmin, axis=-1)
    tmax_final = np.min(tmax, axis=-1)
    
    # Check for valid intersections per ray and return 0 for invalid ones
    valid_intersections = tmin_final <= tmax_final
    result = np.where(valid_intersections, tmax_final, 0.0)
    
    return result

def compute_ray_sphere_intersection(
    ray_origin, ray_direction, sphere_center, sphere_radius, return_first_intersection=False
):
    oc = ray_origin - sphere_center
    a = np.sum(ray_direction * ray_direction, axis=-1)  # not assuming unit length
    b = 2.0 * np.sum(oc * ray_direction, axis=-1)
    c = np.sum(oc * oc, axis=-1) - sphere_radius * sphere_radius

    disc = b * b - 4.0 * a * c
    hit = disc >= 0.0

    # Initialize as "no hit"
    t1 = np.full_like(b, np.inf, dtype=np.float64)
    t2 = np.full_like(b, np.inf, dtype=np.float64)

    # Only compute roots where there is an intersection
    sqrt_disc = np.zeros_like(b, dtype=np.float64)
    sqrt_disc[hit] = np.sqrt(disc[hit].astype(np.float64))
    denom = 2.0 * a

    t1[hit] = (-b[hit] - sqrt_disc[hit]) / denom[hit]
    t2[hit] = (-b[hit] + sqrt_disc[hit]) / denom[hit]

    if return_first_intersection:
        # smallest positive root (enter)
        t_enter = np.where((t1 > 0) & (t2 > 0), np.minimum(t1, t2),
                           np.where(t1 > 0, t1,
                                    np.where(t2 > 0, t2, np.inf)))
        return t_enter
    else:
        # largest positive root (exit)
        t_exit = np.where((t1 > 0) & (t2 > 0), np.maximum(t1, t2),
                          np.where(t1 > 0, t1,
                                   np.where(t2 > 0, t2, np.inf)))
        return t_exit
    
def compute_ray_sphere_intersection_torch(
    ray_origin: torch.Tensor,
    ray_direction: torch.Tensor,
    sphere_center: torch.Tensor,
    sphere_radius,
    return_first_intersection: bool = False,
) -> torch.Tensor:
    """
    Compute parametric t of ray-sphere intersections.
    Ray: p(t) = ray_origin + t * ray_direction
    Returns either the entering (smallest positive) or exiting (largest positive) t.
    If no positive root: returns +inf.

    Shapes:
        ray_origin, ray_direction, sphere_center: (..., 3)
        sphere_radius: scalar (float) or tensor broadcastable to (...)
    """
    dtype = ray_origin.dtype
    device = ray_origin.device

    r = torch.as_tensor(sphere_radius, device=device, dtype=dtype)
    oc = ray_origin - sphere_center

    a = (ray_direction * ray_direction).sum(dim=-1)          
    b = 2.0 * (oc * ray_direction).sum(dim=-1)               
    c = (oc * oc).sum(dim=-1) - r * r                        

    disc = b * b - 4.0 * a * c                               
    hit = disc >= 0.0

    # Initialize as "no hit"
    t1 = torch.full_like(b, float('inf'), dtype=dtype)
    t2 = torch.full_like(b, float('inf'), dtype=dtype)

    # Compute roots only where discriminant >= 0 and denom != 0
    sqrt_disc = torch.zeros_like(b, dtype=dtype)
    sqrt_disc = torch.where(hit, torch.sqrt(disc.to(dtype)), sqrt_disc)

    denom = 2.0 * a
    mask = hit & (denom != 0)

    t1 = torch.where(mask, (-b - sqrt_disc) / denom, t1)
    t2 = torch.where(mask, (-b + sqrt_disc) / denom, t2)

    if return_first_intersection:
        # smallest positive root (enter)
        both_pos = (t1 > 0) & (t2 > 0)
        t_enter = torch.where(both_pos, torch.minimum(t1, t2),
                              torch.where(t1 > 0, t1,
                                          torch.where(t2 > 0, t2, torch.full_like(t1, float('inf')))))
        return t_enter
    else:
        # largest positive root (exit)
        both_pos = (t1 > 0) & (t2 > 0)
        t_exit = torch.where(both_pos, torch.maximum(t1, t2),
                             torch.where(t1 > 0, t1,
                                         torch.where(t2 > 0, t2, torch.full_like(t1, float('inf')))))
        return t_exit

def compute_ray_plane_intersection_torch(ray_origin, ray_direction, plane_point, plane_normal):
    denom = torch.dot(plane_normal, ray_direction)
    if torch.abs(denom) < 1e-6:
        return float('inf')  # No intersection, ray is parallel to plane

    t = torch.dot(plane_point - ray_origin, plane_normal) / denom
    if t < 0:
        return float('-inf')  # Intersection is behind the ray origin
    return t

def map_directions_to_2D(ray_pos: np.ndarray, ray_dir: np.ndarray, shell_center: np.ndarray, coords_dir, is_dir_local=False) -> np.ndarray:
    if coords_dir is None:
        return cartesian_to_spherical_normalized(ray_dir) * 2.0 - 1.0 # Scale to [-1, 1] range

    if not is_dir_local:
        # Maps to local coordinates based on the specified coords_dir system
        localY = shell_center - ray_pos
        localY = localY / np.linalg.norm(localY, axis=-1, keepdims=True)
        dot = np.sum(ray_dir * localY, axis=-1)
        if np.any(dot < 0.0):
            raise ValueError("Ray directions not aligned with local Y axis")
        ray_dir = world_to_local(localY, ray_dir)

    if coords_dir == 'spherical':
        ray_dir = cartesian_to_hemisphere_normalized(ray_dir)
    elif coords_dir == 'spherical_full':
        ray_dir = cartesian_to_spherical_normalized(ray_dir)
    elif coords_dir == 'disk_lambert':
        ray_dir = cartesian_to_disk_lambert(ray_dir)
    elif coords_dir == 'disk_orthographic' or coords_dir == 'dual_disk_orthographic':
        ray_dir = cartesian_to_disk_orthographic(ray_dir)
    else:
        raise ValueError(f"Unsupported local coordinate system: {coords_dir}")

    return ray_dir * 2.0 - 1.0  # Scale to [-1, 1] range

def map_directions_to_2D_torch(ray_dir: torch.Tensor, coords_dir, ray_pos=None, shell_center=None, is_dir_local=False) -> torch.Tensor:
    if coords_dir is None:
        return cartesian_to_spherical_normalized_torch(ray_dir) * 2.0 - 1.0 # Scale to [-1, 1] range

    if not is_dir_local:
        assert ray_pos is not None and shell_center is not None, "ray_pos and shell_center must be provided if is_dir_local is False"
        # Maps to local coordinates based on the specified coords_dir system
        localY = shell_center - ray_pos
        localY = localY / torch.norm(localY, dim=-1, keepdim=True)
        dot = torch.sum(ray_dir * localY, dim=-1)
        if torch.any(dot < 0.0):
            bad_indices = torch.nonzero(dot < 0.0, as_tuple=False)
            msg = f"Ray directions not aligned with local Y axis.\ndot: {dot[bad_indices]}\nlocalY: {localY[bad_indices]}\nray_dir: {ray_dir[bad_indices]}"
            raise ValueError(msg)
        ray_dir = world_to_local_torch(localY, ray_dir)

    if coords_dir == 'spherical':
        ray_dir = cartesian_to_hemisphere_normalized_torch(ray_dir)
    elif coords_dir == 'spherical_full':
        ray_dir = cartesian_to_spherical_normalized_torch(ray_dir)
    elif coords_dir == 'disk_lambert':
        ray_dir = cartesian_to_disk_lambert_torch(ray_dir)
    elif coords_dir == 'disk_orthographic' or coords_dir == 'dual_disk_orthographic':
        ray_dir = cartesian_to_disk_orthographic_torch(ray_dir)
    else:
        raise ValueError(f"Unsupported local coordinate system: {coords_dir}")

    return ray_dir * 2.0 - 1.0  # Scale to [-1, 1] range


def map_directions_to_dual_disk_orthographic_torch(
    ray_dir_world: torch.Tensor,
    normal_world: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Map world directions to the shared orthographic disk used by both hemispheres.

    Returns:
      - dir_uv: (N,2) in [-1,1]^2
      - hem:    (N,) where 0 means aligned hemisphere (dot>=0), 1 means opposite
    """
    unit_dir = ray_dir_world / (torch.norm(ray_dir_world, dim=-1, keepdim=True) + 1e-12)
    unit_nrm = normal_world / (torch.norm(normal_world, dim=-1, keepdim=True) + 1e-12)
    dot = torch.sum(unit_dir * unit_nrm, dim=-1)
    hem = (dot < 0.0).to(dtype=torch.long)

    aligned_dir = torch.where(hem.unsqueeze(-1) == 0, unit_dir, -unit_dir)
    dir_local = world_to_local_torch(unit_nrm, aligned_dir)
    dir_uv = torch.stack([dir_local[:, 0], dir_local[:, 2]], dim=-1)
    dir_uv = torch.clamp(dir_uv, -1.0, 1.0)
    return dir_uv, hem


def resolve_dir_frame_mode(raw_mode: str | None, *, default: str = "mesh_normal") -> str:
    """Normalize direction-frame mode names used by training/sampling scripts."""
    mode = str(raw_mode or default).strip().lower()
    if mode in ("shell", "sphere_shell"):
        return "shell"
    if mode in ("mesh", "mesh_normal", "surface_normal"):
        return "mesh_normal"
    raise ValueError(
        f"Unsupported dir_frame_mode='{raw_mode}'. "
        "Use one of: shell, mesh_normal."
    )


def map_world_dirs_to_uv_torch(
    *,
    ray_dir_world: torch.Tensor,
    coords_dir: str,
    dir_world_space: bool,
    dir_frame_mode: str,
    ray_pos_shell: torch.Tensor | None = None,
    shell_center: torch.Tensor | None = None,
    normal_world: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Map world-space directions to 2D UV using either shell or mesh-normal local frames.
    """
    dir_unit = ray_dir_world / (torch.norm(ray_dir_world, dim=-1, keepdim=True) + 1e-12)
    if dir_world_space:
        return map_directions_to_2D_torch(
            ray_dir=dir_unit,
            coords_dir=coords_dir,
            is_dir_local=True,
        )

    mode = resolve_dir_frame_mode(dir_frame_mode, default="mesh_normal")
    if mode == "shell":
        if ray_pos_shell is None or shell_center is None:
            raise RuntimeError("Shell-frame mapping requires ray_pos_shell and shell_center.")
        return map_directions_to_2D_torch(
            ray_dir=dir_unit,
            coords_dir=coords_dir,
            ray_pos=ray_pos_shell,
            shell_center=shell_center,
            is_dir_local=False,
        )

    if normal_world is None:
        raise RuntimeError("mesh_normal dir_frame_mode requires normal_world.")
    nrm_unit = normal_world / (torch.norm(normal_world, dim=-1, keepdim=True) + 1e-12)
    # Fold opposite hemisphere for hemisphere-only mappings.
    if coords_dir in ("spherical", "disk_lambert", "disk_orthographic"):
        dot = torch.sum(dir_unit * nrm_unit, dim=-1, keepdim=True)
        dir_unit = torch.where(dot >= 0.0, dir_unit, -dir_unit)
    dir_local = world_to_local_torch(nrm_unit, dir_unit)
    return map_directions_to_2D_torch(
        ray_dir=dir_local,
        coords_dir=coords_dir,
        is_dir_local=True,
    )


def map_positions_to_uv(sphere_center: np.ndarray, ray_pos: np.ndarray, coords_pos) -> np.ndarray:
    """
    Map 3D ray positions to 2D UV coordinates on the surface of the sphere.
    Uses bounded stereographic projection to map to [-1, 1]².
    """
    vecP = ray_pos - sphere_center
    vecP = vecP / np.linalg.norm(vecP, axis=-1, keepdims=True)

    if coords_pos is None or coords_pos == 'spherical':
        return cartesian_to_spherical_smooth_normalized(vecP) * 2.0 - 1.0
    elif coords_pos == 'octahedral':
        return cartesian_to_octahedral_normalized(vecP) * 2.0 - 1.0
    else:
        raise ValueError(f"Unsupported position coordinate system: {coords_pos}")


def map_position_dir_to_uv_torch(vecP, coords_pos):
    if coords_pos is None or coords_pos == 'spherical':
        return cartesian_to_spherical_smooth_normalized_torch(vecP) * 2.0 - 1.0
    elif coords_pos == 'octahedral':
        return cartesian_to_octahedral_normalized_torch(vecP) * 2.0 - 1.0
    else:
        raise ValueError(f"Unsupported position coordinate system: {coords_pos}")


def map_positions_to_uv_torch(sphere_center: torch.Tensor, ray_pos: torch.Tensor, coords_pos) -> torch.Tensor:
    """
    Map 3D ray positions to 2D UV coordinates on the surface of the sphere.
    Uses bounded stereographic projection to map to [-1, 1]².
    """
    vecP = ray_pos - sphere_center
    vecP = vecP / torch.norm(vecP, dim=-1, keepdim=True)

    return map_position_dir_to_uv_torch(vecP, coords_pos)

def map_uv_to_position_dir_torch(uv_coords: torch.Tensor, coords_pos):
    uv01 = (uv_coords + 1) / 2
    if coords_pos is None or coords_pos == 'spherical':
        return spherical_normalized_to_cartesian_torch(uv01)
    elif coords_pos == 'octahedral':
        return octahedral_to_cartesian_torch(uv01)
    else:
        raise ValueError(f"Unsupported position coordinate system: {coords_pos}")


def map_uv_to_vecP(uv_coords: np.ndarray):
    uv01 = (uv_coords + 1) / 2
    return spherical_normalized_to_cartesian(uv01)

def map_uv_to_vecP_torch(uv_coords: torch.Tensor) -> torch.Tensor:
    uv01 = (uv_coords + 1) / 2
    return spherical_normalized_to_cartesian_torch(uv01)

def save_exr(filename, data, save_per_channel=False, flip_y=True):
    if data.ndim == 2:
        data = data[..., np.newaxis]

    if flip_y:
        data = np.flipud(data)
    if save_per_channel:
        for c in range(data.shape[-1]):
            channel_filename = filename.replace('.exr', f'_channel{c}.exr')
            cv2.imwrite(channel_filename, data[..., c:c+1])
    else:
        data_bgr = data[..., ::-1]
        cv2.imwrite(filename, data_bgr)


def derive_visualization_path_from_ckpt(ckpt_path, suffix="pdf"):
    """
    Derive visualization output path from checkpoint path following experiment directory structure.
    
    Args:
        ckpt_path: Path to checkpoint file (e.g., "experiments/20250803_210753/ckpts/model_epoch010.pt")
        suffix: Suffix to add to the filename (default: "pdf")
        
    Returns:
        Tuple of (visualization_dir, base_filename) where:
        - visualization_dir: Directory for PNG outputs (e.g., "experiments/20250803_210753/visualizations")
        - base_filename: Base filename without extension (e.g., "model_epoch010_pdf")
    """
    ckpt_path = Path(ckpt_path)
    
    # Check if checkpoint is in the new experiment structure
    if "experiments" in ckpt_path.parts and "ckpts" in ckpt_path.parts:
        # Find experiment directory (should be right after "experiments")
        parts = list(ckpt_path.parts)
        exp_idx = parts.index("experiments")
        if exp_idx + 1 < len(parts):
            # Reconstruct path up to experiment directory
            experiment_dir = Path(*parts[:exp_idx + 2])  # experiments/timestamp
            visualization_dir = experiment_dir / "visualizations"
            
            # Extract checkpoint filename without extension and add suffix
            ckpt_name = ckpt_path.stem  # filename without .pt extension
            base_filename = f"{ckpt_name}_{suffix}"
            
            return str(visualization_dir), base_filename
    
    # Fallback to old structure if not in experiment format
    visualization_dir = "visualizations"
    ckpt_name = ckpt_path.stem if hasattr(ckpt_path, 'stem') else Path(ckpt_path).stem
    base_filename = f"{ckpt_name}_{suffix}"
    
    return visualization_dir, base_filename


def bounding_sphere_from_bbox(bbox_min, bbox_max):
    center = (bbox_min + bbox_max) / 2.0
    radius = np.max(bbox_max - bbox_min) / 2.0
    return center, radius


def bounding_sphere_from_h5(data_path):
    """
    Compute the bounding sphere for the dataset.
    
    Args:
        data_path: Path to H5 file to get bounding box info
        
    Returns:
        center: Center of the bounding sphere
        radius: Radius of the bounding sphere
    """
    with h5py.File(data_path, 'r') as f:
        bbox_min = f['bounding_box_min'][:]
        bbox_max = f['bounding_box_max'][:]
        # Check if xml_file path is available in the H5 file
        if 'xml_file' in f.attrs:
            xml_file = f.attrs['xml_file']
            if isinstance(xml_file, bytes):
                xml_file = xml_file.decode('utf-8')
            if os.path.exists(xml_file):
                print(f"Computing bounding sphere from vertices in {xml_file}")
                return bounding_sphere_from_vertices(xml_file)

    print(f"Bounding box min: {bbox_min}, max: {bbox_max}")
    print("Warning: Using bbox-based sphere (less accurate). Consider using bounding_sphere_from_vertices directly.")
    
    return bounding_sphere_from_bbox(bbox_min, bbox_max)

import mitsuba as mi
def _scene_load_uses_unsupported_integrator(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "integrator plugin" in msg and "not found" in msg


def _write_integrator_fallback_xml(
    xml_file,
    *,
    replacement_integrator_type: str = "path",
):
    xml_path = Path(xml_file).resolve()
    tree = ET.parse(xml_path)
    root = tree.getroot()

    changed = False
    for integrator in root.findall("integrator"):
        if integrator.get("type") == replacement_integrator_type:
            continue
        integrator.set("type", replacement_integrator_type)
        changed = True

    if not changed:
        return None

    fd, temp_name = tempfile.mkstemp(
        suffix=".xml",
        prefix=f"{xml_path.stem}.integrator_fallback.",
        dir=str(xml_path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    tree.write(temp_path, encoding="utf-8")
    return temp_path


def load_mitsuba_scene_with_integrator_fallback(
    xml_file,
    *,
    replacement_integrator_type: str = "path",
):
    xml_path = Path(xml_file).resolve()
    try:
        return mi.load_file(str(xml_path))
    except RuntimeError as exc:
        if not _scene_load_uses_unsupported_integrator(exc):
            raise

        temp_xml = _write_integrator_fallback_xml(
            xml_path,
            replacement_integrator_type=replacement_integrator_type,
        )
        if temp_xml is None:
            raise

        print(
            "Warning: Replacing unsupported scene integrator(s) in "
            f"{xml_path} with '{replacement_integrator_type}' for geometry-only parsing."
        )
        try:
            return mi.load_file(str(temp_xml))
        finally:
            temp_xml.unlink(missing_ok=True)


def bounding_box_from_mitsubaxml(xml_file):
    scene = load_mitsuba_scene_with_integrator_fallback(xml_file)
    bbox = scene.bbox()
    bbox_min = np.array(bbox.min, dtype=np.float32)
    bbox_max = np.array(bbox.max, dtype=np.float32)
    return bbox_min, bbox_max

def bounding_sphere_from_mitsubaxml(xml_file):
    """Deprecated: Use bounding_sphere_from_vertices for more accurate results."""
    print("Warning: bounding_sphere_from_mitsubaxml is deprecated. Use bounding_sphere_from_vertices instead.")
    bbox_min, bbox_max = bounding_box_from_mitsubaxml(xml_file)
    return bounding_sphere_from_bbox(bbox_min, bbox_max)

def bounding_sphere_from_vertices(xml_file):
    """
    Compute a tight bounding sphere by sampling points from all shapes in the scene.
    
    For mesh shapes, uses actual vertices.
    For procedural shapes (sphere, rectangle, etc.), samples points from their bounding boxes.
    
    Args:
        xml_file: Path to Mitsuba XML file
        
    Returns:
        center: Center of the bounding sphere (mean of all sampled points)
        radius: Radius of the bounding sphere (max distance from center to any point)
    """
    scene = load_mitsuba_scene_with_integrator_fallback(xml_file)
    
    # Collect all points from all shapes in the scene
    all_points = []
    num_mesh_shapes = 0
    num_procedural_shapes = 0
    
    for shape in scene.shapes():
        # Get the shape's parameters
        params = mi.traverse(shape)
        
        # Look for vertex positions (mesh shapes)
        if 'vertex_positions' in params:
            vertex_data = params['vertex_positions']
            # Convert to numpy array and reshape to (N, 3)
            vertices = np.array(vertex_data).reshape(-1, 3)
            all_points.append(vertices)
            num_mesh_shapes += 1
        else:
            bbox = shape.bbox()
            bbox_min = np.array([float(bbox.min.x), float(bbox.min.y), float(bbox.min.z)], dtype=np.float32)
            bbox_max = np.array([float(bbox.max.x), float(bbox.max.y), float(bbox.max.z)], dtype=np.float32)
            corners = np.array(
                [
                    [x, y, z]
                    for x in (bbox_min[0], bbox_max[0])
                    for y in (bbox_min[1], bbox_max[1])
                    for z in (bbox_min[2], bbox_max[2])
                ],
                dtype=np.float32,
            )
            all_points.append(corners)
            num_procedural_shapes += 1
    
    if len(all_points) == 0:
        raise ValueError("No shapes found in scene")
    
    # Concatenate all points
    all_points = np.vstack(all_points).astype(np.float32)
    
    # Compute center as mean of all points
    center = np.mean(all_points, axis=0)
    
    # Compute radius as max distance from center to any point
    distances = np.linalg.norm(all_points - center[np.newaxis, :], axis=1)
    radius = np.max(distances)
    
    print(f"Computed bounding sphere from {len(all_points)} points")
    print(f"  Mesh shapes: {num_mesh_shapes}, Procedural shapes: {num_procedural_shapes}")
    print(f"Center: {center}, Radius: {radius:.6f}")
    
    return center, radius


import drjit as dr

@dr.syntax
def create_si_from_ps(ps, sampler, time=0.0, active=True):
    si = mi.SurfaceInteraction3f(ps, wavelengths = [])
    si.time = time
    si.wi = si.to_local(ps.n)  # assuming normal direction for wi
    return si

@dr.syntax
def create_emitter_distributions(scene, sampler):
    emitters = scene.emitters()
    active = mi.Bool(True)
    time = 0.0

    dist_floatR = dr.zeros(mi.Float, len(emitters))
    dist_floatB = dr.zeros(mi.Float, len(emitters))
    dist_floatG = dr.zeros(mi.Float, len(emitters))
    for i, emitter in enumerate(emitters):
        ps, pos_weight = emitter.sample_position(time, sampler.next_2d(active), active)

        si = create_si_from_ps(ps, sampler, time, active)
        Le = emitter.eval(si, active)

        flux = Le * pos_weight # No need to sample directions or cosTheta since it is the same for all shapes
        flux_mean = dr.mean(flux, axis=-1)

        dist_floatR[i] = flux_mean[0][0]
        dist_floatB[i] = flux_mean[1][0]
        dist_floatG[i] = flux_mean[2][0]

    return mi.DiscreteDistribution(dist_floatR), mi.DiscreteDistribution(dist_floatG), mi.DiscreteDistribution(dist_floatB)

emitter_distR, emitter_distG, emitter_distB = None, None, None
def sample_initial_ray_and_L(scene, sampler, time=0.0, active=True):
    emitters = scene.emitters_dr()
    shapes = scene.shapes()

    global emitter_distR, emitter_distG, emitter_distB
    if emitter_distR is None or emitter_distG is None or emitter_distB is None:
        print("Creating emitter distribution...")
        emitter_distR, emitter_distG, emitter_distB = create_emitter_distributions(scene, sampler)

    dists = [emitter_distR, emitter_distG, emitter_distB]
    ray = []
    L0 = []
    prim_idx_list = []
    shape_idx_list = []
    for i, dist in enumerate(dists):
        # Importance sampling based on emitter surface areas
        idx, p_sel = dist.sample_pmf(sampler.next_1d(active), active)
        emitter = dr.gather(mi.EmitterPtr, emitters, idx)

        # --- 1) Sample a position on the emitter surface ---
        u_pos = sampler.next_2d(active)
        ps, pos_weight = emitter.sample_position(time, u_pos, active)

        # --- 2) Sample a local outgoing direction ---
        u_dir = sampler.next_2d(active)
        local = mi.warp.square_to_cosine_hemisphere(u_dir)
        dir_pdf = mi.warp.square_to_cosine_hemisphere_pdf(local)

        si = create_si_from_ps(ps, sampler, time, active)

        # --- Build the ray in world space ---
        ray_part = si.spawn_ray(si.to_world(local))
        ray.append(ray_part)

        Le = emitter.eval(si, active)
        cosTheta = dr.maximum(local.z, 0.0)
        L0_part = Le[i] * cosTheta * pos_weight * dr.rcp(dir_pdf) * dr.rcp(p_sel)
        L0.append(L0_part)

        # Prefer a robust ray-intersection to recover the emitter triangle.
        prim_idx = ps.prim_index if hasattr(ps, "prim_index") else mi.UInt32(0)
        shape_idx = mi.UInt32(0)

        eps = mi.Float(1e-4)
        back_ray = mi.Ray3f(ps.p + ps.n * eps, -ps.n)
        si_back = scene.ray_intersect(back_ray, active)
        for s_idx, shape in enumerate(shapes):
            is_this_shape = si_back.shape == shape
            shape_idx[is_this_shape] = mi.UInt32(s_idx)
        prim_idx = dr.select(si_back.is_valid(), si_back.prim_index, prim_idx)

        prim_idx_list.append(prim_idx)
        shape_idx_list.append(shape_idx)
    
    return ray, L0, prim_idx_list, shape_idx_list



@dr.syntax
def trace_nonzero_miss_rays_helper(scene, sampler, initial_ray, initial_L=None, max_depth=-1, active=True):
    L = initial_L if initial_L is not None else mi.Spectrum(0.0)
    f = mi.Spectrum(1.0)
    eta = mi.Float(1.0)
    depth = mi.UInt32(1)
    ray = initial_ray

    bsdf_ctx = mi.BSDFContext(mi.TransportMode.Importance)
    active = mi.Bool(active)
    if max_depth >= 0:
        active &= depth < max_depth

    si = scene.ray_intersect(ray, active)
    last_ray = mi.Ray3f(ray)
    missed = ~si.is_valid()
    active &= si.is_valid()

    while active:
        bsdf = si.bsdf(ray)
        bsdf_sample, bsdf_weight = bsdf.sample(
            bsdf_ctx, si, sampler.next_1d(), sampler.next_2d(), active
        )   

        f[active] *= bsdf_weight
        eta[active] *= bsdf_sample.eta

        fmax = dr.max(f)
        rr_prob = dr.minimum(fmax * dr.square(eta), 1.0) # Clamping to 1, but it should never happen if we choose materials carefully
        rr_continue = sampler.next_1d() < rr_prob
        cont_mask = rr_continue
        f[cont_mask] *= dr.rcp(dr.detach(rr_prob))

        active &= fmax != 0.0
        active &= rr_continue
        active &= bsdf_sample.pdf > 0.0

        ray = si.spawn_ray(si.to_world(bsdf_sample.wo))
        si = scene.ray_intersect(ray, active)

        last_ray[active] = ray
        missed[active] |= ~si.is_valid()

        depth[active] += 1
        if max_depth >= 0:
            active &= depth < max_depth
        active &= si.is_valid()
    
    L *= f
    return dr.detach(L), dr.detach(last_ray), dr.detach(missed)


@dr.syntax
def trace_nonzero_miss_rays_mean(scene, sampler, initial_ray, initial_L=None, max_depth=-1, active=True, quiet=False):
    L, last_ray, missed = trace_nonzero_miss_rays_helper(
        scene, sampler, initial_ray, initial_L, max_depth, active
    )

    nonzero_mask = dr.mean(L) > 0.0
    
    keep = missed & nonzero_mask
    keep_idx = dr.compress(keep)
    N_total = dr.width(keep)
    N_keep = dr.count(keep)[0]
    p_keep = dr.select(N_total > 0, N_keep / N_total, 0.0)

    if not quiet:
        print(f"    Traced {N_total} rays, keeping {N_keep} with non-zero L (p_keep={p_keep:.4f})")

    weight = dr.select(p_keep > 0, dr.rcp(p_keep), 0.0)
    L = dr.gather(mi.Spectrum, L, keep_idx) * weight
    L = dr.mean(L) # Mean of L
    last_ray_pos = dr.gather(mi.Point3f, last_ray.o, keep_idx)
    last_ray_dir = dr.gather(mi.Vector3f, last_ray.d, keep_idx)
    ch_mask = dr.full(mi.UInt32, 0, N_keep)

    L = dr.detach(L)
    last_ray_pos = dr.detach(last_ray_pos)
    last_ray_dir = dr.detach(last_ray_dir)
    ch_mask = dr.detach(ch_mask)

    L = np.array(L).astype(np.float32)
    last_ray_pos = np.array(last_ray_pos).T.astype(np.float32)
    last_ray_dir = np.array(last_ray_dir).T.astype(np.float32)
    ch_mask = np.array(ch_mask).astype(np.uint32)

    return L, last_ray_pos, last_ray_dir, ch_mask


@dr.syntax
def trace_nonzero_miss_perch_rays_helper(
    scene,
    sampler,
    initial_ray,
    channel,
    initial_L=None,
    max_depth=-1,
    rr_depth=1,
    active=True,
    disable_rr=False,
    initial_prim_idx=None,
    initial_shape_idx=None,
):
    L = initial_L if initial_L is not None else mi.Float(0.0)
    f = mi.Float(1.0)
    eta = mi.Float(1.0)
    depth = mi.UInt32(1)
    ray = initial_ray

    bsdf_ctx = mi.BSDFContext(mi.TransportMode.Importance)
    active = mi.Bool(active)
    if max_depth >= 0:
        active &= depth < max_depth

    si = scene.ray_intersect(ray, active)
    last_ray = mi.Ray3f(ray)
    last_n = mi.Vector3f(0.0)
    # Track primitive index and shape index from last valid intersection.
    # Seed with emitter-sampled prim/shape when available to handle immediate misses.
    last_prim_idx = initial_prim_idx if initial_prim_idx is not None else mi.UInt32(0)
    last_shape_idx = initial_shape_idx if initial_shape_idx is not None else mi.UInt32(0)
    
    # Get scene shapes for index lookup (only if tracking prim info)
    shapes = scene.shapes()
    
    missed = ~si.is_valid()
    active &= si.is_valid()

    while active:
        bsdf = si.bsdf(ray)
        bsdf_sample, bsdf_weight = bsdf.sample(
            bsdf_ctx, si, sampler.next_1d(), sampler.next_2d(), active
        )   

        # Update last valid surface info before potentially leaving this surface
        last_prim_idx[active] = si.prim_index
        
        # Convert shape pointer to shape index by comparing against all shapes
        # This is O(num_shapes) but safe for symbolic loops
        for idx, shape in enumerate(shapes):
            is_this_shape = si.shape == shape
            last_shape_idx[active & is_this_shape] = mi.UInt32(idx)

        last_n[active] = si.n
        f[active] *= bsdf_weight[channel]
        eta[active] *= bsdf_sample.eta

        rr_prob = 1.0
        if not disable_rr: # only should use disable_rr if we don't care about energy conservation at all, e.g. for visibility-only rays. For regular path tracing, we should keep RR to avoid bias from finite max depth.
            # Calculate the physical RR probability based on throughput
            base_rr = dr.minimum(f * dr.square(eta), 1.0)  # Clamping to 1, but it should never happen if we choose materials carefully
            # rr_depth=1 matches the original rejection-sampling path: depth starts at 1,
            # so throughput RR is active at every traced bounce.
            use_rr = depth >= rr_depth
            rr_prob = dr.select(use_rr, base_rr, 1.0)
        
        rr_continue = sampler.next_1d() < rr_prob
        cont_mask = rr_continue
        f[cont_mask] *= dr.rcp(dr.detach(rr_prob))

        active &= f != 0.0
        active &= rr_continue
        active &= bsdf_sample.pdf > 0.0

        ray = si.spawn_ray(si.to_world(bsdf_sample.wo))
        si = scene.ray_intersect(ray, active)
        missed[active] |= ~si.is_valid()

        last_ray[active] = ray
        depth[active] += 1
        if max_depth >= 0:
            active &= depth < max_depth
        active &= si.is_valid()
    
    L *= f
    return dr.detach(L), dr.detach(last_ray), dr.detach(last_n), dr.detach(missed), dr.detach(last_prim_idx), dr.detach(last_shape_idx)


def trace_nonzero_miss_rays(scene, sampler, initial_ray, initial_L=None, max_depth=-1, active=True, quiet=False):
    L, last_ray, missed = trace_nonzero_miss_rays_helper(
        scene, sampler, initial_ray, initial_L, max_depth, active
    )

    L_list = []
    last_ray_pos_list = []
    last_ray_dir_list = []
    N_total_list = []
    N_keep_list = []
    p_keep_list = []
    ch_mask_list = []
    for c in range(L.shape[0]):
        L_c = L[c]
        nonzero_mask_c = L_c > 0.0
        keep_c = missed & nonzero_mask_c
        keep_idx_c = dr.compress(keep_c)
        N_total_c = dr.width(keep_c)
        N_keep_c = dr.count(keep_c)[0]
        p_keep_c = dr.select(N_total_c > 0, N_keep_c / N_total_c, 0.0)
        weight_c = dr.select(p_keep_c > 0, dr.rcp(p_keep_c), 0.0)

        L_c = dr.gather(mi.Float, L_c, keep_idx_c) * weight_c
        last_ray_pos_c = dr.gather(mi.Point3f, last_ray.o, keep_idx_c)
        last_ray_dir_c = dr.gather(mi.Vector3f, last_ray.d, keep_idx_c)

        L_c = dr.detach(L_c)
        last_ray_pos_c = dr.detach(last_ray_pos_c)
        last_ray_dir_c = dr.detach(last_ray_dir_c)
        ch_mask_c = dr.full(mi.UInt32, c, N_keep_c)

        L_c = np.array(L_c).astype(np.float32)
        last_ray_pos_c = np.array(last_ray_pos_c).T.astype(np.float32)
        last_ray_dir_c = np.array(last_ray_dir_c).T.astype(np.float32)
        ch_mask_c = np.array(ch_mask_c).astype(np.uint32)

        L_list.append(L_c)
        last_ray_pos_list.append(last_ray_pos_c)
        last_ray_dir_list.append(last_ray_dir_c)
        ch_mask_list.append(ch_mask_c)

        N_total_list.append(N_total_c)
        N_keep_list.append(N_keep_c)
        p_keep_list.append(p_keep_c)
    
    if not quiet:
        for c in range(L.shape[0]):
            print(f"    Channel {c}: Traced {N_total_list[c]} rays, keeping {N_keep_list[c]} with non-zero L (p_keep={p_keep_list[c]:.4f})")

    # Concat results and return separate channel flags
    L = np.concatenate(L_list, axis=0)
    last_ray_pos = np.concatenate(last_ray_pos_list, axis=0)
    last_ray_dir = np.concatenate(last_ray_dir_list, axis=0)
    ch_mask = np.concatenate(ch_mask_list, axis=0)

    # Shuffle to mix channels
    perm = np.random.permutation(L.shape[0])
    L = L[perm]
    last_ray_pos = last_ray_pos[perm]
    last_ray_dir = last_ray_dir[perm]
    ch_mask = ch_mask[perm]

    return L, last_ray_pos, last_ray_dir, ch_mask


def trace_nonzero_miss_rays_torch(
    scene,
    sampler,
    initial_ray,
    initial_L=None,
    max_depth=-1,
    rr_depth=1,
    active=True,
    device=None,
    quiet=False,
    return_normal=False,
    disable_rr=False,
    initial_prim_idx=None,
    initial_shape_idx=None,
):
    """
    GPU-native version that returns PyTorch tensors directly without CPU conversion.
    
    Args:
        scene: Mitsuba scene
        sampler: Mitsuba sampler
        initial_ray: Initial ray
        ch_mask: Channel mask
        initial_L: Initial radiance (optional)
        max_depth: Maximum ray depth (-1 for unlimited)
        rr_depth: Russian roulette depth threshold
        active: Active mask
        device: PyTorch device (e.g., 'cuda:0'). If None, uses CPU.
        quiet: Whether to suppress output
        return_normal: Whether to return surface normals
    Returns:
        Tuple of PyTorch tensors (L, pos, dir, ch_mask[, normals], prim_idx, shape_idx) on the specified device
    """
    import mitsuba as mi
    import drjit as dr

    # Determine device
    if device is None:
        device = torch.device('cpu')
    elif isinstance(device, str):
        device = torch.device(device)
    use_cuda = device.type == 'cuda'

    L_list = []
    last_ray_pos_list = []
    last_ray_dir_list = []
    normal_list = [] if return_normal else None
    prim_idx_list = []
    shape_idx_list = []
    ch_mask_list = []

    for c in range(len(initial_ray)):
        prim_init_c = initial_prim_idx[c] if initial_prim_idx is not None else None
        shape_init_c = initial_shape_idx[c] if initial_shape_idx is not None else None
        L_c, last_ray, last_n, missed, last_prim_idx, last_shape_idx = trace_nonzero_miss_perch_rays_helper(
            scene=scene,
            sampler=sampler,
            initial_ray=initial_ray[c],
            channel=c,
            initial_L=initial_L[c],
            max_depth=max_depth,
            rr_depth=rr_depth,
            active=active,
            disable_rr=disable_rr,
            initial_prim_idx=prim_init_c,
            initial_shape_idx=shape_init_c,
        )

        nonzero_mask_c = L_c > 0.0
        keep_c = missed & nonzero_mask_c
        keep_idx_c = dr.compress(keep_c)
        N_total_c = dr.width(keep_c)
        N_keep_c = dr.count(keep_c)[0]
        p_keep_c = dr.select(N_total_c > 0, N_keep_c / N_total_c, 0.0)
        weight_c = p_keep_c

        L_c = dr.gather(mi.Float, L_c, keep_idx_c) * weight_c
        last_ray_pos_c = dr.gather(mi.Point3f, last_ray.o, keep_idx_c)
        last_ray_dir_c = dr.gather(mi.Vector3f, last_ray.d, keep_idx_c)
        if return_normal:
            nx_c = dr.gather(mi.Float, last_n.x, keep_idx_c)
            ny_c = dr.gather(mi.Float, last_n.y, keep_idx_c)
            nz_c = dr.gather(mi.Float, last_n.z, keep_idx_c)
            last_n_c = mi.Vector3f(nx_c, ny_c, nz_c)
        else:
            last_n_c = None
        
        last_prim_idx_c = dr.gather(mi.UInt32, last_prim_idx, keep_idx_c)
        last_shape_idx_c = dr.gather(mi.UInt32, last_shape_idx, keep_idx_c)
        
        L_c = dr.detach(L_c)
        last_ray_pos_c = dr.detach(last_ray_pos_c)
        last_ray_dir_c = dr.detach(last_ray_dir_c)
        if return_normal:
            last_n_c = dr.detach(last_n_c)
        last_prim_idx_c = dr.detach(last_prim_idx_c)
        last_shape_idx_c = dr.detach(last_shape_idx_c)

        if use_cuda and hasattr(dr, 'cuda'):
            # Direct GPU to GPU transfer (Mitsuba CUDA -> PyTorch CUDA)
            # DrJit tensors can be converted directly to PyTorch on GPU using .torch()
            try:
                # Convert DrJit arrays to PyTorch tensors on GPU
                # We use .clone() to ensure we own the memory and avoid issues if DrJit reuses buffers
                L_c_torch = L_c.torch().clone()
                pos_c_torch = last_ray_pos_c.torch().clone()
                dir_c_torch = last_ray_dir_c.torch().clone()
                if return_normal:
                    n_c_torch = last_n_c.torch().clone()
                # PyTorch DLPack doesn't support UInt32, use numpy intermediate
                prim_idx_c_torch = torch.from_numpy(np.array(last_prim_idx_c).astype(np.int32)).to(device)
                shape_idx_c_torch = torch.from_numpy(np.array(last_shape_idx_c).astype(np.int32)).to(device)
                
                # Robust reshape based on L_c_torch size (N)
                # DrJit Point3f is usually SoA (3, N), we want (N, 3)
                N = L_c_torch.shape[0]
                
                # Ensure pos is (N, 3)
                if pos_c_torch.numel() == 3 * N:
                    # Assume SoA layout (3, N) from DrJit
                    # We use contiguous() to ensure memory is physically rearranged
                    pos_c_torch = pos_c_torch.reshape(3, N).T.contiguous()
                
                # Ensure dir is (N, 3)
                if dir_c_torch.numel() == 3 * N:
                    # Assume SoA layout (3, N) from DrJit
                    # We use contiguous() to ensure memory is physically rearranged
                    dir_c_torch = dir_c_torch.reshape(3, N).T.contiguous()
                if return_normal and n_c_torch.numel() == 3 * N:
                    n_c_torch = n_c_torch.reshape(3, N).T.contiguous()
                
                # Ensure tensors are on the correct device
                if pos_c_torch.device != device:
                    L_c_torch = L_c_torch.to(device)
                    pos_c_torch = pos_c_torch.to(device)
                    dir_c_torch = dir_c_torch.to(device)
                    if return_normal:
                        n_c_torch = n_c_torch.to(device)
                    prim_idx_c_torch = prim_idx_c_torch.to(device)
                    shape_idx_c_torch = shape_idx_c_torch.to(device)
                    
            except (AttributeError, RuntimeError):
                # Fallback: DrJit -> NumPy -> PyTorch (with CPU intermediate)
                L_c_torch = torch.from_numpy(np.array(L_c).astype(np.float32)).to(device)
                pos_c_torch = torch.from_numpy(np.array(last_ray_pos_c).T.astype(np.float32)).to(device)
                dir_c_torch = torch.from_numpy(np.array(last_ray_dir_c).T.astype(np.float32)).to(device)
                if return_normal:
                    n_c_torch = torch.from_numpy(np.array(last_n_c).T.astype(np.float32)).to(device)
                prim_idx_c_torch = torch.from_numpy(np.array(last_prim_idx_c).astype(np.int32)).to(device)
                shape_idx_c_torch = torch.from_numpy(np.array(last_shape_idx_c).astype(np.int32)).to(device)
        else:
            # CPU path
            L_c_torch = torch.from_numpy(np.array(L_c).astype(np.float32))
            pos_c_torch = torch.from_numpy(np.array(last_ray_pos_c).T.astype(np.float32))
            dir_c_torch = torch.from_numpy(np.array(last_ray_dir_c).T.astype(np.float32))
            if return_normal:
                n_c_torch = torch.from_numpy(np.array(last_n_c).T.astype(np.float32))
            prim_idx_c_torch = torch.from_numpy(np.array(last_prim_idx_c).astype(np.int32))
            shape_idx_c_torch = torch.from_numpy(np.array(last_shape_idx_c).astype(np.int32))
            
            if device.type != 'cpu':
                L_c_torch = L_c_torch.to(device)
                pos_c_torch = pos_c_torch.to(device)
                dir_c_torch = dir_c_torch.to(device)
                if return_normal:
                    n_c_torch = n_c_torch.to(device)
                prim_idx_c_torch = prim_idx_c_torch.to(device)
                shape_idx_c_torch = shape_idx_c_torch.to(device)
        
        # Create channel mask tensor
        ch_mask_c = torch.full((L_c_torch.shape[0],), c, dtype=torch.int32, device=device)
        
        L_list.append(L_c_torch)
        last_ray_pos_list.append(pos_c_torch)
        last_ray_dir_list.append(dir_c_torch)
        if return_normal:
            normal_list.append(n_c_torch)
        prim_idx_list.append(prim_idx_c_torch)
        shape_idx_list.append(shape_idx_c_torch)
        ch_mask_list.append(ch_mask_c)
        
        if not quiet:
            print(f"    Channel {c}: Traced {N_total_c} rays, keeping {N_keep_c} with non-zero L (p_keep={p_keep_c:.4f})")
    
    
    # Concatenate results on GPU
    L = torch.cat(L_list, dim=0)
    last_ray_pos = torch.cat(last_ray_pos_list, dim=0)
    last_ray_dir = torch.cat(last_ray_dir_list, dim=0)
    if return_normal:
        normals = torch.cat(normal_list, dim=0)
    prim_idx = torch.cat(prim_idx_list, dim=0)
    shape_idx = torch.cat(shape_idx_list, dim=0)
    ch_mask = torch.cat(ch_mask_list, dim=0)
    
    # Shuffle to mix channels (on GPU)
    perm = torch.randperm(L.shape[0], device=device)
    L = L[perm]
    last_ray_pos = last_ray_pos[perm]
    last_ray_dir = last_ray_dir[perm]
    if return_normal:
        normals = normals[perm]
    prim_idx = prim_idx[perm]
    shape_idx = shape_idx[perm]
    ch_mask = ch_mask[perm]
    
    # Build return tuple based on what was requested
    result = [L, last_ray_pos, last_ray_dir, ch_mask]
    if return_normal:
        result.append(normals)
    result.append(prim_idx)
    result.append(shape_idx)
    return tuple(result)


def recommend_tile_size(theta_resolution, phi_resolution):
    """
    Recommend an appropriate tile size based on a simple threshold.
    If total rays exceed 128x128, use 128x128 tiles (16384 rays).
    
    Returns:
        Recommended tile size
    """
    total_rays = theta_resolution * phi_resolution
    max_safe_rays = 128 * 128  # 16384 rays - known to work on GPU
    
    # If total resolution is within safe limits, process all at once
    if total_rays <= max_safe_rays:
        return total_rays
    
    # Otherwise, use 128x128 tiles
    return max_safe_rays

def kdir_from_coords(coords_2d, coords_dir=None):
    coords_2d = (coords_2d + 1) * 0.5  # Scale from [-1, 1] to [0, 1]
    if coords_dir is None or coords_dir == 'spherical_full':
        return spherical_normalized_to_cartesian_K(coords_2d).astype(np.float32)
    if coords_dir == 'spherical':
        return (0.5 * spherical_normalized_to_cartesian_K(coords_2d)).astype(np.float32)
    if coords_dir == 'disk_lambert':
        return disk_lambert_to_cartesian_K(coords_2d.shape[0]).astype(np.float32)
    if coords_dir == 'disk_orthographic' or coords_dir == 'dual_disk_orthographic':
        return disk_orthographic_to_cartesian_K(coords_2d.shape[0]).astype(np.float32)
    
    
    raise ValueError(f"Unsupported coords_dir: {coords_dir}")

def kpos_from_coords(n_shell, coords_2d, radius, coords_pos=None):
    coords_2d = (coords_2d + 1) * 0.5  # Scale from [-1, 1] to [0, 1]
    if coords_pos is None or coords_pos == 'spherical':
        return spherical_normalized_to_cartesian_K(coords_2d).astype(np.float32) * (radius ** 2)
    if coords_pos == 'octahedral':
        return cartesian_to_octahedral_normalized_pos_K(n_shell, radius).astype(np.float32)
    
    raise ValueError(f"Unsupported coords_pos: {coords_pos}")

def kdir_from_coords_torch(coords_2d: torch.Tensor, coords_dir: str | None = None) -> torch.Tensor:
    # [-1,1] -> [0,1]
    coords01 = (coords_2d + 1.0) * 0.5
    dev, dt = coords01.device, coords01.dtype

    if coords_dir is None or coords_dir == 'spherical_full':
        k = spherical_normalized_to_cartesian_K_torch(coords01)
        return k.to(torch.float32)

    if coords_dir == 'spherical':
        k = 0.5 * spherical_normalized_to_cartesian_K_torch(coords01)
        return k.to(torch.float32)

    if coords_dir == 'disk_lambert':
        N = coords01.shape[0]
        k = disk_lambert_to_cartesian_K_torch((N,), device=dev, dtype=dt)
        return k.to(torch.float32)

    if coords_dir == 'disk_orthographic' or coords_dir == 'dual_disk_orthographic':
        N = coords01.shape[0]
        k = disk_orthographic_to_cartesian_K_torch((N,), device=dev, dtype=dt)
        return k.to(torch.float32)

    raise ValueError(f"Unsupported coords_dir: {coords_dir}")


def kpos_from_coords_torch(
    n_shell: torch.Tensor,
    coords_2d: torch.Tensor,
    radius: float | torch.Tensor,
    coords_pos: str | None = None
) -> torch.Tensor:
    coords01 = (coords_2d + 1.0) * 0.5

    if coords_pos is None or coords_pos == 'spherical':
        k = cartesian_to_spherical_pos_K_torch(coords01, radius)
        return k.to(torch.float32)

    if coords_pos == 'octahedral':
        k = cartesian_to_octahedral_normalized_pos_K_torch(n_shell, radius)
        return k.to(torch.float32)

    raise ValueError(f"Unsupported coords_pos: {coords_pos}")

@torch.no_grad()
def prob_4D(model_uncond, model_cond, pos_torch, dir_torch, Kpos_torch, Kdir_torch, channel_conditioning=False, tile_size=-1):
    """"
    Compute the prob of the combined conditional and unconditional models.
    """
    samples_uncond = pos_torch
    condition_uncond = None
    samples_cond = dir_torch
    condition_cond = pos_torch

    # NF learns samples in the [0,1] range
    samples_cond = (samples_cond + 1.0) * 0.5
    samples_uncond = (samples_uncond + 1.0) * 0.5
    
    N_total = samples_uncond.shape[0]
    if tile_size == -1:
        tile_size = N_total
    log_prob_uncond_list = []
    log_prob_cond_list = []
    for start in range(0, N_total, tile_size):
        end = min(start + tile_size, N_total)

        if not channel_conditioning:
            log_prob_uncond_tile = model_uncond.log_prob(
                x=samples_uncond[start:end], c=condition_uncond[start:end] if condition_uncond is not None else None
            )
            log_prob_cond_tile = model_cond.log_prob(
                x=samples_cond[start:end], c=condition_cond[start:end] if condition_cond is not None else None
            )
        else:
            log_prob_uncond_tile = []
            log_prob_cond_tile = []
            for i in range(3):
                ch_cond = torch.full((end - start, 1), float(i), device=pos_torch.device)
                condition_cond_ch = torch.cat([condition_cond[start:end], ch_cond], dim=1)
                condition_uncond_ch = ch_cond

                log_prob_cond_ch = model_cond.log_prob(
                    x=samples_cond[start:end], c=condition_cond_ch
                )
                log_prob_uncond_ch = model_uncond.log_prob(
                    x=samples_uncond[start:end], c=condition_uncond_ch
                )

                log_prob_cond_tile.append(log_prob_cond_ch)
                log_prob_uncond_tile.append(log_prob_uncond_ch)
            
            log_prob_cond_tile = torch.stack(log_prob_cond_tile, dim=-1)   
            log_prob_uncond_tile = torch.stack(log_prob_uncond_tile, dim=-1)

        log_prob_uncond_list.append(log_prob_uncond_tile)
        log_prob_cond_list.append(log_prob_cond_tile)

    
    log_prob_uncond = torch.cat(log_prob_uncond_list, dim=0)
    log_prob_cond = torch.cat(log_prob_cond_list, dim=0)
    
    log_prob = log_prob_uncond + log_prob_cond
    out = log_prob.exp() / (Kdir_torch * Kpos_torch).unsqueeze(-1)

    return out

@dr.wrap(source='torch', target='drjit')
@dr.syntax
def torch_to_dr(tensor):
    return tensor

@dr.wrap(source='drjit', target='torch')
def dr_to_torch(arr):
    return arr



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


def create_optimizer(model, args):
    lr = args.lr
    optimizer_str = getattr(args, "optimizer", "prodigy")
    if optimizer_str == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=5e-4,
            amsgrad=True,
        )
    elif optimizer_str == "prodigy":
        from prodigyopt import Prodigy

        lr = 1.0
        optimizer = Prodigy(model.parameters(), lr=lr, safeguard_warmup=True, use_bias_correction=True, weight_decay=0.01)
    elif optimizer_str == "lion":
        from lion_pytorch import Lion

        lr = lr / 3.0
        weight_decay = 5e-4 * 3.0
        optimizer = Lion(model.parameters(), lr=lr, weight_decay=weight_decay, use_triton=False)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return optimizer, lr
