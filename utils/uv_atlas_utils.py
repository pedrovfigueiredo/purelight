"""
UV Atlas Utilities for p(x) Training.

This module provides functions for:
- Loading UV atlas data from NPZ files
- Mapping 3D positions to UV coordinates using triangle indices
- Rasterizing values in UV space
- Rendering wireframe overlays
"""
import numpy as np
import torch
from pathlib import Path


def load_atlas(npz_path: str) -> dict:
    """
    Load UV atlas data from NPZ file.
    
    Args:
        npz_path: Path to atlas.npz file
        
    Returns:
        Dictionary with atlas data:
        - vertices: (V, 3) float32 - atlas mesh vertices in world space
        - faces: (F, 3) int32 - face indices into vertices
        - uvs: (U, 2) float32 - UV coordinates in [0, 1]
        - uv_faces: (F, 3) int32 - UV face indices (same face indexing as faces)
        - jacobians: (F,) float32 - per-triangle Jacobian (area_3d / area_uv)
        - areas_3d: (F,) float32 - per-triangle 3D area
        - areas_uv: (F,) float32 - per-triangle UV area
        - total_area_3d: float - total 3D surface area
        - total_area_uv: float - total UV area
        - original_shape_idx: (F,) int32 - original scene shape index for each face (optional)
        - original_prim_idx: (F,) int32 - original scene primitive index for each face (optional)
        - original_shape_sig: (F,) str - geometry signature for each face (optional)
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Atlas file not found: {npz_path}")
    
    data = np.load(npz_path)
    
    result = {
        'vertices': data['vertices'].astype(np.float32),
        'faces': data['faces'].astype(np.int32),
        'uvs': data['uvs'].astype(np.float32),
        'uv_faces': data['uv_faces'].astype(np.int32),
        'jacobians': data['jacobians'].astype(np.float32),
        'areas_3d': data['areas_3d'].astype(np.float32),
        'areas_uv': data['areas_uv'].astype(np.float32),
        'total_area_3d': float(data['total_area_3d']),
        'total_area_uv': float(data['total_area_uv']),
        'vmapping': data['vmapping'].astype(np.int32) if 'vmapping' in data else None,
    }
    if 'atlas_width' in data:
        raw = data['atlas_width']
        if isinstance(raw, np.ndarray) and raw.size == 1:
            raw = raw.item()
        result['atlas_width'] = int(raw)
    else:
        result['atlas_width'] = None
    if 'atlas_height' in data:
        raw = data['atlas_height']
        if isinstance(raw, np.ndarray) and raw.size == 1:
            raw = raw.item()
        result['atlas_height'] = int(raw)
    else:
        result['atlas_height'] = None
    
    # Load origin mapping if available (for multi-shape scene support)
    if 'original_shape_idx' in data and 'original_prim_idx' in data:
        result['original_shape_idx'] = data['original_shape_idx'].astype(np.int32)
        result['original_prim_idx'] = data['original_prim_idx'].astype(np.int32)
    else:
        result['original_shape_idx'] = None
        result['original_prim_idx'] = None
    if 'original_shape_sig' in data:
        sig = data['original_shape_sig']
        if sig.dtype.kind in ("S", "O"):
            sig = sig.astype("U")
        result['original_shape_sig'] = sig
    else:
        result['original_shape_sig'] = None
    
    return result


def build_scene_to_atlas_mapping(
    original_shape_idx: np.ndarray,
    original_prim_idx: np.ndarray,
) -> dict:
    """
    Build a lookup table from (scene_shape_idx, scene_prim_idx) to atlas_prim_idx.
    
    This is used during training to translate ray-traced (shape_idx, prim_idx)
    from the original scene to the corresponding atlas face index.
    
    Args:
        original_shape_idx: (F,) int32 array of original scene shape indices
        original_prim_idx: (F,) int32 array of original scene primitive indices
        
    Returns:
        Dictionary mapping (shape_idx, prim_idx) -> atlas_prim_idx
    """
    if original_shape_idx is None or original_prim_idx is None:
        raise ValueError("Origin mapping not available in atlas data")
    
    mapping = {}
    num_faces = len(original_shape_idx)
    for atlas_idx in range(num_faces):
        s_idx = int(original_shape_idx[atlas_idx])
        p_idx = int(original_prim_idx[atlas_idx])
        if s_idx < 0 or p_idx < 0:
            continue
        mapping[(s_idx, p_idx)] = atlas_idx
    
    return mapping


def build_scene_to_atlas_mapping_tensors(
    original_shape_idx: np.ndarray,
    original_prim_idx: np.ndarray,
    device: torch.device = None,
) -> tuple:
    """
    Build tensor-based lookup structures for efficient batched mapping.
    
    For each shape, compute:
    1. A per-shape offset into a flat indices array
    2. A flat array of atlas indices for each (shape_idx, prim_idx)
    
    This enables O(1) lookup per sample using tensor indexing.
    
    Args:
        original_shape_idx: (F,) int32 array of original scene shape indices
        original_prim_idx: (F,) int32 array of original scene primitive indices
        device: torch device for output tensors
        
    Returns:
        Tuple of (shape_offsets, max_prims_per_shape, lookup_table) where:
        - shape_offsets: (num_shapes,) tensor of offsets into lookup_table
        - max_prims_per_shape: int, maximum primitives per shape
        - lookup_table: (num_shapes, max_prims_per_shape) tensor, -1 for invalid
    """
    if device is None:
        device = torch.device('cpu')
    
    if original_shape_idx is None or original_prim_idx is None:
        raise ValueError("Origin mapping not available in atlas data")
    
    valid_mask = (original_shape_idx >= 0) & (original_prim_idx >= 0)
    if not np.any(valid_mask):
        raise ValueError("Origin mapping contains no valid (shape, prim) entries")

    num_shapes = int(original_shape_idx[valid_mask].max()) + 1
    max_prims_per_shape = int(original_prim_idx[valid_mask].max()) + 1
    
    # Create lookup table: shape_idx, prim_idx -> atlas_idx
    # Initialize with -1 (invalid)
    lookup_table = torch.full(
        (num_shapes, max_prims_per_shape), -1, 
        dtype=torch.int32, device=device
    )
    
    # Fill in valid mappings
    valid_indices = np.where(valid_mask)[0]
    for atlas_idx in valid_indices:
        s_idx = int(original_shape_idx[atlas_idx])
        p_idx = int(original_prim_idx[atlas_idx])
        lookup_table[s_idx, p_idx] = atlas_idx
    
    return lookup_table


def build_scene_to_atlas_mapping_sig_tensors(
    original_shape_sig: np.ndarray,
    original_prim_idx: np.ndarray,
    device: torch.device = None,
) -> tuple[torch.Tensor, dict]:
    """
    Build tensor-based lookup structures for signature-based mapping.

    Args:
        original_shape_sig: (F,) array of shape signatures (hex strings)
        original_prim_idx: (F,) int32 array of original scene primitive indices
        device: torch device for output tensors

    Returns:
        Tuple of (lookup_table, sig_to_row) where:
        - lookup_table: (num_sigs, max_prims) tensor, -1 for invalid
        - sig_to_row: dict mapping signature string -> row index
    """
    if device is None:
        device = torch.device('cpu')

    if original_shape_sig is None or original_prim_idx is None:
        raise ValueError("Origin signature mapping not available in atlas data")

    sig = np.asarray(original_shape_sig)
    if sig.dtype.kind in ("S", "O"):
        sig = sig.astype("U")

    valid_mask = (sig != "") & (original_prim_idx >= 0)
    if not np.any(valid_mask):
        raise ValueError("Origin signature mapping contains no valid entries")

    sig_to_row: dict[str, int] = {}
    for s in sig[valid_mask]:
        if s not in sig_to_row:
            sig_to_row[s] = len(sig_to_row)

    num_rows = len(sig_to_row)
    max_prims_per_shape = int(original_prim_idx[valid_mask].max()) + 1

    lookup_table = torch.full(
        (num_rows, max_prims_per_shape), -1,
        dtype=torch.int32, device=device
    )

    valid_indices = np.where(valid_mask)[0]
    for atlas_idx in valid_indices:
        row = sig_to_row[sig[atlas_idx]]
        p_idx = int(original_prim_idx[atlas_idx])
        lookup_table[row, p_idx] = atlas_idx

    return lookup_table, sig_to_row


def translate_scene_to_atlas_indices(
    shape_idx: torch.Tensor,
    prim_idx: torch.Tensor,
    lookup_table: torch.Tensor,
    shape_sig_lut: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Translate scene (shape_idx, prim_idx) to atlas prim_idx using lookup table.
    
    Args:
        shape_idx: (N,) scene shape indices
        prim_idx: (N,) scene primitive indices within each shape
        lookup_table: (num_rows, max_prims) lookup tensor from build_scene_to_atlas_mapping_tensors
        shape_sig_lut: (num_shapes,) tensor mapping scene shape_idx -> signature row index
        
    Returns:
        atlas_prim_idx: (N,) atlas primitive indices
        valid: (N,) bool mask indicating valid mappings (shape/prim exists in atlas)
    """
    device = shape_idx.device
    lookup_table = lookup_table.to(device)

    num_rows, max_prims = lookup_table.shape

    if shape_sig_lut is None:
        # Index by shape_idx directly.
        s_clamped = shape_idx.clamp(0, num_rows - 1).long()
        p_clamped = prim_idx.clamp(0, max_prims - 1).long()
        atlas_prim_idx = lookup_table[s_clamped, p_clamped]
        out_of_range = (shape_idx < 0) | (shape_idx >= num_rows) | (prim_idx < 0) | (prim_idx >= max_prims)
        valid = (~out_of_range) & (atlas_prim_idx >= 0)
        return atlas_prim_idx, valid

    # Signature-based lookup: shape_idx -> signature row -> atlas idx
    shape_sig_lut = shape_sig_lut.to(device)
    num_shapes = shape_sig_lut.shape[0]

    s_clamped = shape_idx.clamp(0, num_shapes - 1).long()
    p_clamped = prim_idx.clamp(0, max_prims - 1).long()

    sig_row = shape_sig_lut[s_clamped].long()
    row_clamped = sig_row.clamp(0, num_rows - 1)
    atlas_prim_idx = lookup_table[row_clamped, p_clamped]

    out_of_range = (
        (shape_idx < 0) | (shape_idx >= num_shapes)
        | (prim_idx < 0) | (prim_idx >= max_prims)
        | (sig_row < 0) | (sig_row >= num_rows)
    )
    valid = (~out_of_range) & (atlas_prim_idx >= 0)
    atlas_prim_idx = torch.where(valid, atlas_prim_idx, torch.full_like(atlas_prim_idx, -1))

    return atlas_prim_idx, valid


def compute_barycentric_torch(
    p: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
) -> torch.Tensor:
    """
    Compute barycentric coordinates for points relative to triangles.
    
    Uses cross-product based computation that works for any 3D triangle orientation.
    
    Args:
        p: (N, 3) or (N, 2) query points
        v0, v1, v2: (N, 3) or (N, 2) triangle vertices
        
    Returns:
        (N, 3) barycentric coordinates [u, v, w] where p = u*v0 + v*v1 + w*v2
    """
    if p.shape[-1] == 2:
        # 2D case: add zero Z coordinate
        zeros = torch.zeros_like(p[..., :1])
        p = torch.cat([p, zeros], dim=-1)
        v0 = torch.cat([v0, zeros], dim=-1)
        v1 = torch.cat([v1, zeros], dim=-1)
        v2 = torch.cat([v2, zeros], dim=-1)
    
    # Compute edge vectors
    e0 = v1 - v0  # (N, 3)
    e1 = v2 - v0  # (N, 3)
    e2 = p - v0   # (N, 3)
    
    # Compute triangle normal (unnormalized) via cross product
    # Area of triangle = 0.5 * |n|
    n = torch.cross(e0, e1, dim=-1)  # (N, 3)
    
    # Area of full triangle (squared to avoid sqrt)
    area_sq = (n * n).sum(dim=-1)  # (N,)
    
    # Compute sub-triangle areas via cross products
    # Barycentric coord for v2: area of triangle (v0, v1, p) / area of (v0, v1, v2)
    n_v2 = torch.cross(e0, e2, dim=-1)
    w = (n * n_v2).sum(dim=-1) / (area_sq + 1e-12)  # Signed area ratio
    
    # Barycentric coord for v1: area of triangle (v0, p, v2) / area of (v0, v1, v2)
    n_v1 = torch.cross(e2, e1, dim=-1)
    v = (n * n_v1).sum(dim=-1) / (area_sq + 1e-12)
    
    # Barycentric coord for v0
    u = 1.0 - v - w
    
    return torch.stack([u, v, w], dim=-1)


def map_positions_to_uv_atlas(
    pos_3d: torch.Tensor,
    prim_idx: torch.Tensor,
    atlas_vertices: torch.Tensor,
    atlas_faces: torch.Tensor,
    atlas_uvs: torch.Tensor,
    atlas_uv_faces: torch.Tensor,
    shape_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Map 3D positions to UV coordinates using triangle indices and barycentric interpolation.
    
    Args:
        pos_3d: (N, 3) 3D positions in world space
        prim_idx: (N,) primitive (triangle) indices
        atlas_vertices: (V, 3) atlas mesh vertices
        atlas_faces: (F, 3) face indices
        atlas_uvs: (U, 2) UV coordinates
        atlas_uv_faces: (F, 3) UV face indices
        shape_idx: (N,) shape indices (currently unused, for future multi-shape support)
        
    Returns:
        uv: (N, 2) UV coordinates in [0, 1]
        valid: (N,) bool mask indicating valid mappings
    """
    device = pos_3d.device
    N = pos_3d.shape[0]
    
    # Ensure atlas data is on the same device
    atlas_vertices = atlas_vertices.to(device)
    atlas_faces = atlas_faces.to(device)
    atlas_uvs = atlas_uvs.to(device)
    atlas_uv_faces = atlas_uv_faces.to(device)
    
    # Validate primitive indices - these should always be valid from ray tracing
    num_faces = atlas_faces.shape[0]
    out_of_bounds = (prim_idx < 0) | (prim_idx >= num_faces)
    if out_of_bounds.any():
        num_invalid = out_of_bounds.sum().item()
        raise ValueError(
            f"Invalid primitive indices: {num_invalid}/{N} indices are out of bounds "
            f"(expected 0 to {num_faces-1}). This likely indicates a mismatch between "
            f"the ray-traced scene and the UV atlas mesh."
        )
    
    # Get triangle vertices for each point
    face_indices = atlas_faces[prim_idx]  # (N, 3)
    v0 = atlas_vertices[face_indices[:, 0]]  # (N, 3)
    v1 = atlas_vertices[face_indices[:, 1]]  # (N, 3)
    v2 = atlas_vertices[face_indices[:, 2]]  # (N, 3)
    
    # Compute barycentric coordinates
    bary = compute_barycentric_torch(pos_3d, v0, v1, v2)  # (N, 3)
    
    # Get UV vertices for each triangle
    uv_face_indices = atlas_uv_faces[prim_idx]  # (N, 3)
    uv0 = atlas_uvs[uv_face_indices[:, 0]]  # (N, 2)
    uv1 = atlas_uvs[uv_face_indices[:, 1]]  # (N, 2)
    uv2 = atlas_uvs[uv_face_indices[:, 2]]  # (N, 2)
    
    # Interpolate UV coordinates using barycentric weights
    uv = bary[:, 0:1] * uv0 + bary[:, 1:2] * uv1 + bary[:, 2:3] * uv2
    
    # Mark invalid if barycentric coords are way outside [0,1]
    # (small tolerance for numerical precision)
    valid = (bary.min(dim=-1).values > -0.1) & (bary.max(dim=-1).values < 1.1)
    
    return uv, valid


def get_jacobian_for_triangles(
    prim_idx: torch.Tensor,
    jacobians: torch.Tensor,
) -> torch.Tensor:
    """
    Get Jacobian values for given triangle indices.
    
    Args:
        prim_idx: (N,) primitive indices
        jacobians: (F,) per-triangle Jacobians
        
    Returns:
        (N,) Jacobians for each point
    """
    device = prim_idx.device
    jacobians = jacobians.to(device)
    num_faces = jacobians.shape[0]
    
    # Validate - should never happen if prim_idx comes from valid ray intersections
    out_of_bounds = (prim_idx < 0) | (prim_idx >= num_faces)
    if out_of_bounds.any():
        num_invalid = out_of_bounds.sum().item()
        raise ValueError(
            f"Invalid primitive indices in get_jacobian_for_triangles: "
            f"{num_invalid} indices are out of bounds (expected 0 to {num_faces-1})."
        )
    
    return jacobians[prim_idx]


def rasterize_uv_pdf(
    uvs: torch.Tensor,
    values: torch.Tensor,
    width: int,
    height: int,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Rasterize values at UV positions to an image using histogram binning.
    
    Args:
        uvs: (N, 2) UV coordinates in [0, 1]
        values: (N,) or (N, C) values to accumulate
        width, height: output image dimensions
        normalize: if True, normalize so that sum equals 1
        
    Returns:
        (H, W) or (H, W, C) accumulated values
    """
    device = uvs.device
    
    # Clamp UVs to valid range
    u = torch.clamp(uvs[:, 0], 0.0, 1.0 - 1e-6)
    v = torch.clamp(uvs[:, 1], 0.0, 1.0 - 1e-6)
    
    # Convert to pixel coordinates
    px = (u * width).long()
    py = ((1.0 - v) * height).long()  # Flip V for image coordinates
    
    # Clamp to valid range
    px = torch.clamp(px, 0, width - 1)
    py = torch.clamp(py, 0, height - 1)
    
    # Compute linear indices
    linear_idx = py * width + px
    
    if values.dim() == 1:
        # Single channel
        image = torch.zeros(height * width, device=device, dtype=values.dtype)
        image.scatter_add_(0, linear_idx, values)
        image = image.reshape(height, width)
    else:
        # Multi-channel
        C = values.shape[-1]
        image = torch.zeros(height * width, C, device=device, dtype=values.dtype)
        linear_idx_expanded = linear_idx.unsqueeze(-1).expand(-1, C)
        image.scatter_add_(0, linear_idx_expanded, values)
        image = image.reshape(height, width, C)
    
    if normalize:
        total = image.sum()
        if total > 0:
            image = image / total
    
    return image


def query_uv_pdf_dense(
    model,
    width: int,
    height: int,
    condition: torch.Tensor | None = None,
    device: torch.device = None,
    tile_size: int = 65536,
) -> torch.Tensor:
    """
    Query the model for p(uv) at a dense grid of UV coordinates.
    
    Args:
        model: NF model with log_prob method
        width, height: resolution of the output
        condition: (1, D) condition to broadcast, or None
        device: torch device
        tile_size: batch size for model queries
        
    Returns:
        (H, W) or (H, W, C) array of p(uv) values
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create UV grid
    u = (torch.arange(width, device=device) + 0.5) / width
    v = 1.0 - (torch.arange(height, device=device) + 0.5) / height  # Flip for image coords
    uu, vv = torch.meshgrid(u, v, indexing='xy')
    uv_grid = torch.stack([uu.flatten(), vv.flatten()], dim=-1)  # (H*W, 2)
    
    # Model expects samples in [0, 1]
    samples = uv_grid  # Already in [0, 1]
    
    total = samples.shape[0]
    log_prob_list = []
    
    model.eval()
    with torch.no_grad():
        for start in range(0, total, tile_size):
            end = min(total, start + tile_size)
            batch = samples[start:end]
            
            if condition is not None:
                cond_batch = condition.expand(batch.shape[0], -1)
                log_prob = model.log_prob(x=batch, c=cond_batch)
            else:
                log_prob = model.log_prob(x=batch, c=None)
            
            log_prob_list.append(log_prob)
    
    log_prob = torch.cat(log_prob_list, dim=0)
    prob = log_prob.exp()
    
    # Reshape to image
    if prob.dim() == 1:
        prob = prob.reshape(height, width)
    else:
        prob = prob.reshape(height, width, -1)
    
    return prob


def render_uv_wireframe_overlay(
    image: np.ndarray,
    uvs: np.ndarray,
    uv_faces: np.ndarray,
    edge_color: tuple = (0.2, 0.2, 0.2),
    edge_width: int = 1,
) -> np.ndarray:
    """
    Overlay triangle wireframe on UV atlas image.
    
    Args:
        image: (H, W, C) base image (will be copied)
        uvs: (U, 2) UV coordinates in [0, 1]
        uv_faces: (F, 3) face indices
        edge_color: RGB color for edges (normalized)
        edge_width: line width in pixels
        
    Returns:
        (H, W, C) image with wireframe overlay
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Warning: PIL not available, skipping wireframe overlay")
        return image
    
    H, W = image.shape[:2]
    C = image.shape[2] if image.ndim == 3 else 1
    
    # Convert to uint8 for PIL
    img_max = np.abs(image).max()
    if img_max > 0:
        img_norm = np.clip(image / img_max, 0, 1)
    else:
        img_norm = image
    img_uint8 = (img_norm * 255).astype(np.uint8)
    
    if C == 1:
        img_uint8 = np.repeat(img_uint8, 3, axis=2)
    
    pil_img = Image.fromarray(img_uint8)
    draw = ImageDraw.Draw(pil_img)
    
    # Convert edge color to uint8
    edge_color_uint8 = tuple(int(c * 255) for c in edge_color)
    
    # Draw edges
    for face in uv_faces:
        uv0, uv1, uv2 = uvs[face]
        # Convert UV to pixel coordinates
        p0 = (int(uv0[0] * W), int((1 - uv0[1]) * H))
        p1 = (int(uv1[0] * W), int((1 - uv1[1]) * H))
        p2 = (int(uv2[0] * W), int((1 - uv2[1]) * H))
        
        draw.line([p0, p1], fill=edge_color_uint8, width=edge_width)
        draw.line([p1, p2], fill=edge_color_uint8, width=edge_width)
        draw.line([p2, p0], fill=edge_color_uint8, width=edge_width)
    
    # Convert back to float
    result = np.array(pil_img).astype(np.float32) / 255.0
    
    # Scale back to original range
    if img_max > 0:
        result = result * img_max
    
    if C == 1:
        result = result[..., 0:1]
    
    return result


def build_uv_island_mask(
    uvs: np.ndarray,
    uv_faces: np.ndarray,
    width: int,
    height: int,
    *,
    dtype=np.uint8,
) -> np.ndarray:
    """
    Rasterize UV triangles into a binary mask.

    Returns:
        (H, W) mask with 1 inside the atlas islands and 0 outside.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV (cv2) is required to build UV island masks.") from exc

    mask = np.zeros((height, width), dtype=dtype)
    for face in uv_faces:
        uv0, uv1, uv2 = uvs[face]
        uv0 = np.clip(uv0, 0.0, 1.0 - 1e-6)
        uv1 = np.clip(uv1, 0.0, 1.0 - 1e-6)
        uv2 = np.clip(uv2, 0.0, 1.0 - 1e-6)
        p0 = (int(uv0[0] * width), int((1.0 - uv0[1]) * height))
        p1 = (int(uv1[0] * width), int((1.0 - uv1[1]) * height))
        p2 = (int(uv2[0] * width), int((1.0 - uv2[1]) * height))
        pts = np.array([p0, p1, p2], dtype=np.int32)
        cv2.fillConvexPoly(mask, pts, 1)
    return mask


