from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mitsuba as mi
import numpy as np

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2


def save_exr(filename: str, data: np.ndarray, save_per_channel: bool = False, flip_y: bool = True) -> None:
    if data.ndim == 2:
        data = data[..., np.newaxis]

    if flip_y:
        data = np.flipud(data)
    if save_per_channel:
        for c in range(data.shape[-1]):
            channel_filename = filename.replace(".exr", f"_channel{c}.exr")
            cv2.imwrite(channel_filename, data[..., c : c + 1])
    else:
        data_bgr = data[..., ::-1]
        cv2.imwrite(filename, data_bgr)


def _scene_load_uses_unsupported_integrator(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "integrator plugin" in msg and "not found" in msg


def _write_integrator_fallback_xml(
    xml_file: str | Path,
    *,
    replacement_integrator_type: str = "path",
) -> Path | None:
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
    xml_file: str | Path,
    *,
    replacement_integrator_type: str = "path",
) -> mi.Scene:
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


def bounding_sphere_from_vertices(xml_file: str | Path) -> tuple[np.ndarray, float]:
    """
    Compute a tight bounding sphere by sampling points from all shapes in the scene.

    For mesh shapes, uses actual vertices.
    For procedural shapes (sphere, rectangle, etc.), samples points from their bounding boxes.
    """
    scene = load_mitsuba_scene_with_integrator_fallback(xml_file)

    all_points: list[np.ndarray] = []
    num_mesh_shapes = 0
    num_procedural_shapes = 0

    for shape in scene.shapes():
        params = mi.traverse(shape)

        if "vertex_positions" in params:
            vertex_data = params["vertex_positions"]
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

    if not all_points:
        raise ValueError("No shapes found in scene")

    points = np.vstack(all_points).astype(np.float32)
    center = np.mean(points, axis=0)
    distances = np.linalg.norm(points - center[np.newaxis, :], axis=1)
    radius = float(np.max(distances))

    print(f"Computed bounding sphere from {len(points)} points")
    print(f"  Mesh shapes: {num_mesh_shapes}, procedural shapes: {num_procedural_shapes}")
    print(f"  Center: {center}, Radius: {radius}")
    return center, radius
