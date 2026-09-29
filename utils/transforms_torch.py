import torch

_TINY = 1e-12

# ---------- Spherical <-> Cartesian ----------

def spherical_to_cartesian_torch(dirs_spherical: torch.Tensor) -> torch.Tensor:
    """
    dirs_spherical[..., 0] = theta in [0, pi]
    dirs_spherical[..., 1] = phi   in [0, 2*pi]
    returns: (..., 3)
    """
    theta = dirs_spherical[..., 0]
    phi   = dirs_spherical[..., 1]
    sinT, cosT = torch.sin(theta), torch.cos(theta)
    sinP, cosP = torch.sin(phi),   torch.cos(phi)
    x = sinT * cosP
    y = sinT * sinP
    z = cosT
    return torch.stack((x, y, z), dim=-1)

def spherical_normalized_to_cartesian_torch(dirs_spherical_norm: torch.Tensor) -> torch.Tensor:
    """
    dirs_spherical_norm[..., 0] in [0,1] -> theta in [0,pi]
    dirs_spherical_norm[..., 1] in [0,1] -> phi   in [0,2*pi]
    """
    pi = torch.pi
    scales = torch.tensor([pi, 2.0 * pi], device=dirs_spherical_norm.device, dtype=dirs_spherical_norm.dtype)
    dirs_spherical = dirs_spherical_norm * scales
    return spherical_to_cartesian_torch(dirs_spherical)

def hemispherical_normalized_to_cartesian_torch(dirs_spherical_norm: torch.Tensor) -> torch.Tensor:
    """
    dirs_spherical_norm[..., 0] in [0,1] -> theta in [0,pi / 2]
    dirs_spherical_norm[..., 1] in [0,1] -> phi   in [0,2*pi]
    """
    pi = torch.pi
    scales = torch.tensor([pi / 2, 2.0 * pi], device=dirs_spherical_norm.device, dtype=dirs_spherical_norm.dtype)
    dirs_spherical = dirs_spherical_norm * scales
    return spherical_to_cartesian_torch(dirs_spherical)


def sample_uniform_sphere(batch_size, device='cpu', dtype=torch.float32):
    """
    Generates random 3D unit vectors uniformly distributed on the unit sphere.
    """
    # 1. Sample z uniformly from [-1, 1]
    z = torch.rand((batch_size, 1), device=device, dtype=dtype) * 2.0 - 1.0
    
    # 2. Sample phi uniformly from [0, 2*pi]
    phi = torch.rand((batch_size, 1), device=device, dtype=dtype) * 2.0 * torch.pi
    
    # 3. Compute x and y
    # r is the radius of the slice at height z: r = sqrt(1 - z^2)
    r = torch.sqrt((1.0 - z**2).clamp(min=1e-8))
    x = r * torch.cos(phi)
    y = r * torch.sin(phi)
    
    return torch.cat([x, y, z], dim=1)


def sample_aligned_hemisphere(normals):
    """
    Generates random direction vectors uniformly distributed on the hemisphere
    aligned with the given normal vectors.
    
    Args:
        normals: (B, 3) tensor of unit vectors (the surface normals).
    Returns:
        (B, 3) tensor of unit vectors on the hemisphere centered at 'normals'.
    """
    B, _ = normals.shape
    device = normals.device
    dtype = normals.dtype
    
    # --- Step A: Generate Local Hemispherical Samples (Z is 'up') ---
    
    # 1. Sample z uniformly from [0, 1] (Positive Z only)
    z_local = torch.rand((B, 1), device=device, dtype=dtype)
    
    # 2. Sample phi uniformly
    phi = torch.rand((B, 1), device=device, dtype=dtype) * 2.0 * torch.pi
    
    # 3. Convert to Cartesian (Local Frame)
    r = torch.sqrt((1.0 - z_local**2).clamp(min=1e-8))
    x_local = r * torch.cos(phi)
    y_local = r * torch.sin(phi)
    
    # local_vecs shape: (B, 3)
    local_vecs = torch.cat([x_local, y_local, z_local], dim=1)
    
    # --- Step B: Rotate Local Samples to Align with Normals ---
    
    # 1. Establish the Basis (TBN)
    # The normal is our target Z axis
    z_axis = torch.nn.functional.normalize(normals, dim=1)
    
    # Helper 'up' vector to generate orthogonal axes
    # We default to (0, 1, 0), but swap to (1, 0, 0) if normal is too close to Y
    up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype).expand(B, 3)
    mask = torch.abs(z_axis[:, 1]) > 0.999
    # We must clone 'up' to avoid in-place modification errors if it's involved in gradients later
    if mask.any():
        up_fix = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype).expand(B, 3)
        up = torch.where(mask.unsqueeze(1), up_fix, up)

    # Tangent (X) and Bitangent (Y)
    x_axis = torch.cross(up, z_axis, dim=1)
    x_axis = torch.nn.functional.normalize(x_axis, dim=1)
    
    y_axis = torch.cross(z_axis, x_axis, dim=1)
    y_axis = torch.nn.functional.normalize(y_axis, dim=1)
    
    # 2. Build Rotation Matrix: [x_axis | y_axis | z_axis]
    rot_mat = torch.stack((x_axis, y_axis, z_axis), dim=2) # Shape (B, 3, 3)
    
    # 3. Apply Rotation: R * v
    # unsqueeze local_vecs to (B, 3, 1) for batch matmul, then squeeze back
    aligned_dirs = torch.bmm(rot_mat, local_vecs.unsqueeze(-1)).squeeze(-1)
    
    return aligned_dirs


def spherical_smooth_normalized_to_cartesian_torch(dirs_spherical_norm: torch.Tensor) -> torch.Tensor:
    """
    theta: [0,1] -> [0,pi]
    phi:   [0,1] -> [-pi, pi]
    """
    pi = torch.pi
    theta = dirs_spherical_norm[..., 0] * pi
    phi   = (dirs_spherical_norm[..., 1] - 0.5) * (2.0 * pi)
    dirs_spherical = torch.stack((theta, phi), dim=-1)
    return spherical_to_cartesian_torch(dirs_spherical)

def safe_acos_torch(val: torch.Tensor) -> torch.Tensor:
    return torch.arccos(torch.clamp(val, -1.0, 1.0))

def cartesian_to_spherical_smooth_torch(vec: torch.Tensor) -> torch.Tensor:
    """
    Returns theta in [0,pi], phi in [-pi, pi]
    """
    vec = vec / (torch.linalg.norm(vec, dim=-1, keepdim=True) + _TINY)
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    theta = safe_acos_torch(z)
    phi = torch.atan2(y, x)  # [-pi, pi]
    return torch.stack((theta, phi), dim=-1)

def cartesian_to_spherical_torch(vec: torch.Tensor) -> torch.Tensor:
    """
    Returns theta in [0,pi], phi in [0, 2*pi]
    """
    tp = cartesian_to_spherical_smooth_torch(vec)
    phi = tp[..., 1]
    phi = torch.where(phi < 0, phi + 2.0 * torch.pi, phi)
    return torch.stack((tp[..., 0], phi), dim=-1)

def cartesian_to_spherical_smooth_normalized_torch(cartesian_coords: torch.Tensor) -> torch.Tensor:
    """
    theta in [0,1], phi in [0,1] (shifted/normalized from [-pi,pi])
    """
    sph = cartesian_to_spherical_smooth_torch(cartesian_coords)
    theta = sph[..., 0] / torch.pi
    phi   = sph[..., 1] / (2.0 * torch.pi) + 0.5
    return torch.stack((theta, phi), dim=-1)

def cartesian_to_spherical_normalized_torch(cartesian_coords: torch.Tensor) -> torch.Tensor:
    """
    theta in [0,1], phi in [0,1]
    """
    sph = cartesian_to_spherical_torch(cartesian_coords)
    theta = sph[..., 0] / torch.pi
    phi   = sph[..., 1] / (2.0 * torch.pi)
    return torch.stack((theta, phi), dim=-1)

def cartesian_to_hemisphere_normalized_torch(cartesian_coords: torch.Tensor) -> torch.Tensor:
    """
    As no código original: usa phi de [0,2*pi] e divide por pi.
    Mantida a mesma convenção.
    """
    sph = cartesian_to_spherical_torch(cartesian_coords)
    theta = sph[..., 0] / torch.pi
    phi   = sph[..., 1] / torch.pi
    return torch.stack((theta, phi), dim=-1)

# ---------- Disk mappings (orthographic / Lambert) ----------

def cartesian_to_disk_orthographic_torch(dirs: torch.Tensor) -> torch.Tensor:
    """
    dirs[...,1] >= 0 expected
    returns in [0,1]^2
    """
    x = dirs[..., 0]
    z = dirs[..., 2]
    return (torch.stack((x, z), dim=-1) + 1.0) * 0.5

def cartesian_to_disk_lambert_torch(dirs: torch.Tensor) -> torch.Tensor:
    """
    Equal-area mapping of hemisphere (y>=0) to disk; returns in [0,1]^2
    """
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]
    denom = torch.sqrt(1.0 + torch.abs(y))
    u = x / denom
    v = z / denom
    return (torch.stack((u, v), dim=-1) + 1.0) * 0.5

def cartesian_to_disks_lambert_sphere_torch(dirs: torch.Tensor) -> torch.Tensor:
    """
    Sphere to two equal-area disks:
    upper hemisphere -> [0,1], lower hemisphere -> shifted by -1 ([-2,-1])
    """
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]
    lower = y < 0
    ay = torch.abs(y)
    denom = torch.sqrt(1.0 + ay)
    u = x / denom
    v = z / denom
    uv = torch.stack((u, v), dim=-1)
    shift = torch.where(lower.unsqueeze(-1), torch.ones_like(uv), torch.zeros_like(uv))
    return uv - shift

def disk_lambert_to_cartesian_torch(uvs: torch.Tensor) -> torch.Tensor:
    """
    uvs in [0,1]^2 -> hemisphere y>=0
    """
    u = uvs[..., 0] * 2.0 - 1.0
    v = uvs[..., 1] * 2.0 - 1.0
    r2 = u * u + v * v
    y = torch.clamp(1.0 - r2, min=0.0)
    denom = torch.sqrt(1.0 + y)
    x = u * denom
    z = v * denom
    return torch.stack((x, y, z), dim=-1)

def disk_ortho_to_cartesian_torch(uvs: torch.Tensor) -> torch.Tensor:
    """
    uvs in [0,1]^2 -> hemisphere y>=0 (orthographic inverse)
    """
    u = uvs[..., 0] * 2.0 - 1.0
    v = uvs[..., 1] * 2.0 - 1.0
    r2 = u * u + v * v
    y = torch.sqrt(torch.clamp(1.0 - r2, min=0.0, max=1.0))
    return torch.stack((u, y, v), dim=-1)

# ---------- Octahedral mapping ----------

def cartesian_to_octahedral_normalized_torch(dirs: torch.Tensor) -> torch.Tensor:
    """
    dirs on unit sphere -> uv in [0,1]^2 (octahedral normalized)
    """
    abs_dirs = torch.abs(dirs)
    sum_abs = abs_dirs.sum(dim=-1, keepdim=True)
    norm_dirs = dirs / (sum_abs + 1e-8)

    u = norm_dirs[..., 0]
    v = norm_dirs[..., 1]
    w = norm_dirs[..., 2]

    mask = w < 0.0
    # Fold lower hemisphere without in-place on views
    u_fold = (1.0 - torch.abs(v)) * torch.sign(u)
    v_fold = (1.0 - torch.abs(u)) * torch.sign(v)
    u = torch.where(mask, u_fold, u)
    v = torch.where(mask, v_fold, v)

    u = u * 0.5 + 0.5
    v = v * 0.5 + 0.5
    return torch.stack((u, v), dim=-1)

def octahedral_to_cartesian_torch(uvs: torch.Tensor) -> torch.Tensor:
    """
    uv in [0,1]^2 -> dirs on unit sphere
    """
    u = uvs[..., 0] * 2.0 - 1.0
    v = uvs[..., 1] * 2.0 - 1.0
    z = 1.0 - torch.abs(u) - torch.abs(v)

    mask = z < 0.0
    u_fold = (1.0 - torch.abs(v)) * torch.sign(u)
    v_fold = (1.0 - torch.abs(u)) * torch.sign(v)
    u = torch.where(mask, u_fold, u)
    v = torch.where(mask, v_fold, v)
    # z stays as computed (could be negative before normalization)
    vec = torch.stack((u, v, z), dim=-1)
    vec = vec / (torch.linalg.norm(vec, dim=-1, keepdim=True) + _TINY)
    return vec

# ---------- Stereographic (unbounded & bounded) ----------

def cartesian_to_stereographic_torch(dirs: torch.Tensor, pole_axis: int = 2) -> torch.Tensor:
    """
    Projects from 'north pole' along +axis pole_axis onto equatorial plane.
    Returns unbounded uv (no singularity except at the pole).
    """
    if pole_axis == 0:
        x, y, z = dirs[..., 1], dirs[..., 2], dirs[..., 0]
    elif pole_axis == 1:
        x, y, z = dirs[..., 0], dirs[..., 2], dirs[..., 1]
    else:
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    denom = (1.0 - z).clamp_min(1e-8)
    u = x / denom
    v = y / denom
    return torch.stack((u, v), dim=-1)

def cartesian_to_stereographic_bounded_torch(dirs: torch.Tensor, pole_axis: int = 2, radius: float = 1.0) -> torch.Tensor:
    uv_unbounded = cartesian_to_stereographic_torch(dirs, pole_axis)
    r_unbounded = torch.linalg.norm(uv_unbounded, dim=-1, keepdim=True)
    r_bounded = r_unbounded / (1.0 + r_unbounded) * radius
    direction = uv_unbounded / (r_unbounded + 1e-8)
    uv_bounded = direction * r_bounded
    return uv_bounded

def stereographic_to_cartesian_torch(uvs: torch.Tensor, pole_axis: int = 2) -> torch.Tensor:
    u, v = uvs[..., 0], uvs[..., 1]
    u2v2 = u * u + v * v
    denom = 1.0 + u2v2
    x = 2.0 * u / denom
    y = 2.0 * v / denom
    z = (u2v2 - 1.0) / denom
    if pole_axis == 0:
        return torch.stack((z, x, y), dim=-1)
    elif pole_axis == 1:
        return torch.stack((x, z, y), dim=-1)
    else:
        return torch.stack((x, y, z), dim=-1)

def stereographic_bounded_to_cartesian_torch(uvs: torch.Tensor, pole_axis: int = 2, radius: float = 1.0) -> torch.Tensor:
    r_bounded = torch.linalg.norm(uvs, dim=-1, keepdim=True)
    # avoid exact boundary
    r_bounded = torch.clamp(r_bounded, 0.0, max(radius - 1e-8, 0.0))
    r_unbounded = r_bounded / (radius - r_bounded + 1e-8)
    direction = uvs / (r_bounded + 1e-8)
    uv_unbounded = direction * r_unbounded
    return stereographic_to_cartesian_torch(uv_unbounded, pole_axis)

# ---------- Local <-> World (ONB build via robust reference) ----------

def _build_onb_torch(Y: torch.Tensor):
    """
    Build orthonormal basis (X, Y, Z) given Y as 'up'.
    """
    Y = Y / (torch.linalg.norm(Y, dim=-1, keepdim=True) + _TINY)
    # reference vector r: choose [1,0,0], but if |Y.x|>0.9 choose [0,1,0]
    r = torch.zeros_like(Y)
    r[..., 0] = 1.0
    ref_mask = torch.abs(Y[..., 0]) > 0.9
    alt = torch.zeros_like(Y)
    alt[..., 1] = 1.0
    r = torch.where(ref_mask.unsqueeze(-1), alt, r)
    X = torch.cross(r, Y, dim=-1)
    X = X / (torch.linalg.norm(X, dim=-1, keepdim=True) + _TINY)
    Z = torch.cross(Y, X, dim=-1)
    Z = Z / (torch.linalg.norm(Z, dim=-1, keepdim=True) + _TINY)
    return X, Y, Z

def world_to_local_torch(v: torch.Tensor, dir: torch.Tensor) -> torch.Tensor:
    """
    v: (..., 3) 'up' vector per-sample
    dir: (..., 3) world-space directions
    returns: (..., 3) components in local frame (X,Y,Z)
    """
    X, Y, Z = _build_onb_torch(v)
    dx = (dir * X).sum(dim=-1)
    dy = (dir * Y).sum(dim=-1)
    dz = (dir * Z).sum(dim=-1)
    return torch.stack((dx, dy, dz), dim=-1)

def local_to_world_torch(v: torch.Tensor, dir_local: torch.Tensor) -> torch.Tensor:
    """
    v: (..., 3) 'up' vector per-sample
    dir_local: (..., 3) components in local frame
    returns: (..., 3) world-space directions
    """
    X, Y, Z = _build_onb_torch(v)
    dx = dir_local[..., 0:1]
    dy = dir_local[..., 1:2]
    dz = dir_local[..., 2:3]
    world = dx * X + dy * Y + dz * Z
    return world
