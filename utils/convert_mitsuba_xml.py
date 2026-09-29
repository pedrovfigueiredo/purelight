from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mitsuba as mi
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_scripts.mitsuba_scripts.render_utils import xml_to_dict  # noqa: E402
from vis_scripts.mitsuba_scripts.luminaire.xml_export import (  # noqa: E402
    convert_legacy_scene_dict_to_v3,
    write_scene_dict_xml,
)

_PLY_SCALAR_DTYPES = {
    "char": np.int8,
    "int8": np.int8,
    "uchar": np.uint8,
    "uint8": np.uint8,
    "short": np.int16,
    "int16": np.int16,
    "ushort": np.uint16,
    "uint16": np.uint16,
    "int": np.int32,
    "int32": np.int32,
    "uint": np.uint32,
    "uint32": np.uint32,
    "float": np.float32,
    "float32": np.float32,
    "double": np.float64,
    "float64": np.float64,
}
_PLY_STRUCT_DTYPES = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}
_MESH_CACHE_VERSION = "v3"


@dataclass
class _PlyProperty:
    name: str
    dtype: str
    count_dtype: str | None = None
    item_dtype: str | None = None

    @property
    def is_list(self) -> bool:
        return self.count_dtype is not None and self.item_dtype is not None


@dataclass
class _PlyElement:
    name: str
    count: int
    properties: list[_PlyProperty]


@dataclass
class _PlyHeader:
    path: Path
    fmt: str
    header_size: int
    elements: list[_PlyElement]


def _format_scalar(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.9g}"
    return str(int(value)) if isinstance(value, (int, np.integer)) else str(value)


def _parse_ply_header(path: Path) -> _PlyHeader:
    elements: list[_PlyElement] = []
    current: _PlyElement | None = None

    with path.open("rb") as handle:
        first = handle.readline()
        if first.strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")

        fmt = ""
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"Unexpected EOF while reading PLY header: {path}")
            text = line.decode("ascii", errors="strict").strip()
            if not text:
                continue
            if text == "end_header":
                header_size = handle.tell()
                break
            parts = text.split()
            if parts[0] == "format":
                fmt = parts[1]
                continue
            if parts[0] == "comment":
                continue
            if parts[0] == "element":
                current = _PlyElement(name=parts[1], count=int(parts[2]), properties=[])
                elements.append(current)
                continue
            if parts[0] == "property":
                if current is None:
                    raise ValueError(f"Property defined before element in {path}")
                if parts[1] == "list":
                    current.properties.append(
                        _PlyProperty(
                            name=parts[4],
                            dtype="list",
                            count_dtype=parts[2],
                            item_dtype=parts[3],
                        )
                    )
                else:
                    current.properties.append(_PlyProperty(name=parts[2], dtype=parts[1]))
                continue

    if not fmt:
        raise ValueError(f"Missing PLY format declaration: {path}")
    return _PlyHeader(path=path, fmt=fmt, header_size=header_size, elements=elements)


def _read_binary_scalar(handle, dtype: str) -> Any:
    code = _PLY_STRUCT_DTYPES[dtype]
    size = struct.calcsize(code)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("Unexpected EOF while reading binary PLY scalar")
    return struct.unpack("<" + code, data)[0]


def _read_ply_payload(header: _PlyHeader) -> tuple[np.ndarray, list[dict[str, Any]]]:
    vertex_element = next((element for element in header.elements if element.name == "vertex"), None)
    face_element = next((element for element in header.elements if element.name == "face"), None)
    if vertex_element is None or face_element is None:
        raise ValueError(f"PLY file must contain vertex and face elements: {header.path}")

    vertex_dtype = np.dtype(
        [(prop.name, _PLY_SCALAR_DTYPES[prop.dtype]) for prop in vertex_element.properties if not prop.is_list]
    )

    if header.fmt == "binary_little_endian":
        with header.path.open("rb") as handle:
            handle.seek(header.header_size)
            vertices = np.fromfile(handle, dtype=vertex_dtype, count=vertex_element.count)
            faces: list[dict[str, Any]] = []
            for _ in range(face_element.count):
                face: dict[str, Any] = {}
                for prop in face_element.properties:
                    if prop.is_list:
                        count = int(_read_binary_scalar(handle, prop.count_dtype or "uchar"))
                        item_dtype = _PLY_SCALAR_DTYPES[prop.item_dtype or "int"]
                        values = np.fromfile(handle, dtype=item_dtype, count=count)
                        if len(values) != count:
                            raise ValueError("Unexpected EOF while reading binary PLY list property")
                        face[prop.name] = values.tolist()
                    else:
                        face[prop.name] = _read_binary_scalar(handle, prop.dtype)
                faces.append(face)
            return vertices, faces

    if header.fmt != "ascii":
        raise ValueError(f"Unsupported PLY format '{header.fmt}' in {header.path}")

    with header.path.open("rb") as handle:
        handle.seek(header.header_size)
        vertices = np.zeros(vertex_element.count, dtype=vertex_dtype)
        for index in range(vertex_element.count):
            parts = handle.readline().decode("ascii", errors="strict").split()
            cursor = 0
            for prop in vertex_element.properties:
                if prop.is_list:
                    raise ValueError(f"List properties are not supported on ASCII vertex elements: {header.path}")
                vertices[index][prop.name] = _PLY_SCALAR_DTYPES[prop.dtype](parts[cursor])
                cursor += 1

        faces = []
        for _ in range(face_element.count):
            parts = handle.readline().decode("ascii", errors="strict").split()
            cursor = 0
            face: dict[str, Any] = {}
            for prop in face_element.properties:
                if prop.is_list:
                    count = int(parts[cursor])
                    cursor += 1
                    values = parts[cursor:cursor + count]
                    cursor += count
                    scalar_type = _PLY_SCALAR_DTYPES[prop.item_dtype or "int"]
                    face[prop.name] = [scalar_type(value).item() for value in values]
                else:
                    scalar_type = _PLY_SCALAR_DTYPES[prop.dtype]
                    face[prop.name] = scalar_type(parts[cursor]).item()
                    cursor += 1
            faces.append(face)
        return vertices, faces


def _triangulate_faces(faces: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    triangulated: list[dict[str, Any]] = []
    converted = 0

    for face in faces:
        indices = [int(v) for v in face.get("vertex_indices", [])]
        if len(indices) <= 3:
            triangulated.append(face)
            continue

        converted += 1
        texcoords = face.get("texcoord")
        texcoord_pairs: list[list[float]] | None = None
        if texcoords is not None:
            if len(texcoords) != 2 * len(indices):
                raise ValueError("Unsupported face texcoord layout while triangulating PLY")
            texcoord_pairs = [
                [float(texcoords[2 * idx]), float(texcoords[2 * idx + 1])]
                for idx in range(len(indices))
            ]

        shared = {key: value for key, value in face.items() if key not in {"vertex_indices", "texcoord"}}
        for index in range(1, len(indices) - 1):
            tri = dict(shared)
            tri["vertex_indices"] = [indices[0], indices[index], indices[index + 1]]
            if texcoord_pairs is not None:
                tri["texcoord"] = [
                    *texcoord_pairs[0],
                    *texcoord_pairs[index],
                    *texcoord_pairs[index + 1],
                ]
            triangulated.append(tri)

    return triangulated, converted


def _write_obj_from_triangulated_ply(out_path: Path, *, vertices: np.ndarray, faces: list[dict[str, Any]]) -> Path:
    names = set(vertices.dtype.names or ())
    has_normals = {"nx", "ny", "nz"}.issubset(names)
    if has_normals:
        normals = np.stack([vertices["nx"], vertices["ny"], vertices["nz"]], axis=1).astype(np.float64, copy=False)
        normal_lengths = np.linalg.norm(normals, axis=1)
        has_normals = bool(np.all(np.isfinite(normals)) and np.all(normal_lengths > 1.0e-12))
    has_texcoords = bool(faces) and all("texcoord" in face and len(face["texcoord"]) == 6 for face in faces)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in vertices:
            handle.write(f"v {_format_scalar(row['x'])} {_format_scalar(row['y'])} {_format_scalar(row['z'])}\n")
        if has_texcoords:
            for face in faces:
                texcoords = face["texcoord"]
                for index in range(0, len(texcoords), 2):
                    handle.write(f"vt {_format_scalar(texcoords[index])} {_format_scalar(texcoords[index + 1])}\n")
        if has_normals:
            for row in vertices:
                handle.write(f"vn {_format_scalar(row['nx'])} {_format_scalar(row['ny'])} {_format_scalar(row['nz'])}\n")

        vt_index = 1
        for face in faces:
            indices = [int(v) + 1 for v in face["vertex_indices"]]
            tokens: list[str] = []
            for offset, vertex_index in enumerate(indices):
                if has_texcoords and has_normals:
                    tokens.append(f"{vertex_index}/{vt_index + offset}/{vertex_index}")
                elif has_texcoords:
                    tokens.append(f"{vertex_index}/{vt_index + offset}")
                elif has_normals:
                    tokens.append(f"{vertex_index}//{vertex_index}")
                else:
                    tokens.append(str(vertex_index))
            handle.write("f " + " ".join(tokens) + "\n")
            if has_texcoords:
                vt_index += len(indices)
    return out_path


def _rewrite_ply_for_mitsuba_v3(source_path: str | Path, export_dir: str | Path) -> tuple[str, Path]:
    source_path = Path(source_path).resolve()
    export_dir = Path(export_dir).resolve()
    if source_path.suffix.lower() != ".ply" or not source_path.exists():
        return "ply", source_path

    obj_dir = export_dir / "_v3_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    suffix = hashlib.sha1(f"{_MESH_CACHE_VERSION}:{source_path}".encode("utf-8")).hexdigest()[:10]
    out_path = obj_dir / f"{source_path.stem}.{suffix}.tri.obj"
    try:
        if out_path.stat().st_size > 0 and out_path.stat().st_mtime >= source_path.stat().st_mtime:
            return "obj", out_path
    except FileNotFoundError:
        pass

    header = _parse_ply_header(source_path)
    vertices, faces = _read_ply_payload(header)
    triangulated_faces, converted_faces = _triangulate_faces(faces)

    _write_obj_from_triangulated_ply(out_path, vertices=vertices, faces=triangulated_faces)
    print(
        "Prepared Mitsuba 3 mesh: "
        f"{source_path} -> {out_path} (converted_polygons={converted_faces})"
    )
    return "obj", out_path


def _rewrite_obj_for_mitsuba_v3(source_path: str | Path, export_dir: str | Path) -> tuple[str, Path]:
    source_path = Path(source_path).resolve()
    export_dir = Path(export_dir).resolve()
    if source_path.suffix.lower() != ".obj" or not source_path.exists():
        return "obj", source_path

    obj_dir = export_dir / "_v3_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    suffix = hashlib.sha1(f"{_MESH_CACHE_VERSION}:{source_path}".encode("utf-8")).hexdigest()[:10]
    out_path = obj_dir / f"{source_path.stem}.{suffix}.tri.obj"
    try:
        if out_path.stat().st_size > 0 and out_path.stat().st_mtime >= source_path.stat().st_mtime:
            return "obj", out_path
    except FileNotFoundError:
        pass

    converted_lines: list[str] = []
    ngon_faces = 0
    long_face_lines = 0
    needs_rewrite = False
    with source_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            raw_line = line.rstrip("\r\n")
            stripped = raw_line.strip()
            if stripped.startswith("mtllib "):
                raw_refs = stripped.split(maxsplit=1)[1] if " " in stripped else ""
                if raw_refs:
                    resolved_refs = [str((source_path.parent / ref).resolve()) for ref in raw_refs.split()]
                    converted_lines.append(f"mtllib {' '.join(resolved_refs)}")
                    needs_rewrite = True
                else:
                    converted_lines.append(raw_line)
                continue

            if stripped.startswith("vn "):
                parts = stripped.split()
                if len(parts) >= 4:
                    try:
                        nx, ny, nz = float(parts[1]), float(parts[2]), float(parts[3])
                        if nx == 0.0 and ny == 0.0 and nz == 0.0:
                            converted_lines.append("vn 0.0 1.0 0.0")
                            needs_rewrite = True
                            continue
                    except ValueError:
                        pass

            if not stripped.startswith("f "):
                converted_lines.append(raw_line)
                continue

            face_tokens = stripped.split()[1:]
            if len(raw_line) > 1024:
                long_face_lines += 1
            if len(face_tokens) <= 3:
                converted_lines.append(raw_line)
                continue

            needs_rewrite = True
            ngon_faces += 1
            for idx in range(1, len(face_tokens) - 1):
                converted_lines.append(f"f {face_tokens[0]} {face_tokens[idx]} {face_tokens[idx + 1]}")

    if not needs_rewrite and long_face_lines == 0:
        return "obj", source_path

    out_path.write_text("\n".join(converted_lines) + "\n", encoding="utf-8")
    print(
        "Prepared Mitsuba 3 OBJ: "
        f"{source_path} -> {out_path} (triangulated_faces={ngon_faces}, long_face_lines={long_face_lines})"
    )
    return "obj", out_path


def _prepare_legacy_ply_meshes_for_v3(scene_dict: dict[str, Any], *, export_dir: Path) -> None:
    rewritten: dict[Path, tuple[str, Path]] = {}

    def _visit(node: Any) -> None:
        if isinstance(node, dict):
            node_type = str(node.get("type", "") or "")
            filename = node.get("filename")
            if node_type in {"ply", "obj"} and isinstance(filename, str):
                source_path = Path(filename).resolve()
                if source_path not in rewritten:
                    if node_type == "ply":
                        rewritten[source_path] = _rewrite_ply_for_mitsuba_v3(source_path, export_dir)
                    else:
                        rewritten[source_path] = _rewrite_obj_for_mitsuba_v3(source_path, export_dir)
                rewritten_type, rewritten_path = rewritten[source_path]
                node["type"] = rewritten_type
                node["filename"] = str(rewritten_path)
            for value in node.values():
                _visit(value)
            return
        if isinstance(node, list):
            for item in node:
                _visit(item)

    _visit(scene_dict)


def _set_export_variant() -> str:
    variants = list(mi.variants())
    for candidate in ("scalar_rgb", "llvm_ad_rgb", "cuda_ad_rgb"):
        if candidate in variants:
            mi.set_variant(candidate)
            return candidate
    if not variants:
        raise RuntimeError("No Mitsuba variants available.")
    mi.set_variant(variants[0])
    return variants[0]


def convert_mitsuba_xml_v05_to_v3(src_xml: str | Path, out_xml: str | Path, *, validate_load: bool = False) -> Path:
    src_xml = Path(src_xml).resolve()
    out_xml = Path(out_xml).resolve()
    if not src_xml.exists():
        raise FileNotFoundError(f"Input XML not found: {src_xml}")

    scene_dict = xml_to_dict(
        src_xml,
        normalize_mode="none",
        include_defaults=True,
        preserve_color_space=True,
        include_xml_metadata=True,
    )
    convert_legacy_scene_dict_to_v3(scene_dict)
    _prepare_legacy_ply_meshes_for_v3(scene_dict, export_dir=out_xml.parent)
    write_scene_dict_xml(scene_dict, out_xml, target_version="3")

    if validate_load:
        mi.load_file(str(out_xml))

    return out_xml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert a Mitsuba 0.5 XML scene to Mitsuba 3 XML.")
    parser.add_argument("src_xml", type=str, help="Path to the Mitsuba 0.5 XML scene.")
    parser.add_argument(
        "--out_xml",
        type=str,
        default=None,
        help="Output XML path. Defaults to <src>_v3.xml next to the input scene.",
    )
    parser.add_argument(
        "--validate_load",
        action="store_true",
        help="Load the converted scene with Mitsuba 3 after writing it.",
    )
    return parser


def main() -> None:
    _set_export_variant()
    parser = build_parser()
    args = parser.parse_args()
    src_xml = Path(args.src_xml).resolve()
    out_xml = Path(args.out_xml).resolve() if args.out_xml else src_xml.with_name(f"{src_xml.stem}_v3.xml")
    out_path = convert_mitsuba_xml_v05_to_v3(src_xml, out_xml, validate_load=bool(args.validate_load))
    print(f"Converted Mitsuba 0.5 scene to Mitsuba 3 XML: {out_path}")
    if args.validate_load:
        print("Validated converted scene with Mitsuba 3.")


if __name__ == "__main__":
    main()
