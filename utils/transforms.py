import numpy as np
import torch

def spherical_to_cartesian(dirs_spherical):
    sinTheta = np.sin(dirs_spherical[:, 0])
    cosTheta = np.cos(dirs_spherical[:, 0])
    sinPhi = np.sin(dirs_spherical[:, 1])
    cosPhi = np.cos(dirs_spherical[:, 1])
    return np.stack(
        (sinTheta * cosPhi, sinTheta * sinPhi, cosTheta), axis=-1
    )

def spherical_to_cartesian_torch(dirs_spherical):
    sinTheta = torch.sin(dirs_spherical[:, 0])
    cosTheta = torch.cos(dirs_spherical[:, 0])
    sinPhi = torch.sin(dirs_spherical[:, 1])
    cosPhi = torch.cos(dirs_spherical[:, 1])
    return torch.stack(
        (sinTheta * cosPhi, sinTheta * sinPhi, cosTheta), axis=-1
    )

def spherical_normalized_to_cartesian(dirs_spherical_norm):
    dirs_spherical = dirs_spherical_norm * np.array([np.pi, 2 * np.pi])
    return spherical_to_cartesian(dirs_spherical)

def spherical_normalized_to_cartesian_torch(dirs_spherical_norm):
    dirs_spherical = dirs_spherical_norm * torch.tensor([np.pi, 2 * np.pi], device=dirs_spherical_norm.device)
    return spherical_to_cartesian_torch(dirs_spherical)


def spherical_smooth_normalized_to_cartesian(dirs_spherical_norm):
    # Denormalize back to original spherical ranges
    theta = dirs_spherical_norm[:, 0] * np.pi  # [0, 1] -> [0, π]
    phi = (dirs_spherical_norm[:, 1] - 0.5) * (2 * np.pi)  # [0, 1] -> [-π, π]
    
    # Stack back into spherical coordinates format
    dirs_spherical = np.stack([theta, phi], axis=-1)
    
    # Use the regular spherical to cartesian conversion
    return spherical_to_cartesian(dirs_spherical)


def safe_acos(val):
    return np.arccos(np.clip(val, -1, 1))

def cartesian_to_spherical_smooth(vec):
    vec = vec / np.linalg.norm(vec, axis=-1, keepdims=True)
    theta = safe_acos(vec[..., 2])
    phi = np.arctan2(vec[..., 1], vec[..., 0]) # returns in [-pi, pi]
    return np.stack((theta, phi), axis=-1)

def cartesian_to_spherical(vec):
    thetaphi = cartesian_to_spherical_smooth(vec)
    thetaphi[..., 1][thetaphi[..., 1] < 0] += 2 * np.pi  # Ensure phi is in [0, 2*pi]
    return thetaphi

def cartesian_to_spherical_smooth_normalized(cartesian_coords):
    spherical_coords = cartesian_to_spherical_smooth(cartesian_coords)
    spherical_coords[:, 0] /= np.pi  # Normalize theta to [0, 1]
    spherical_coords[:, 1] /= (2 * np.pi)
    spherical_coords[:, 1] += 0.5  # Shift phi to [0, 1]
    return spherical_coords

def cartesian_to_spherical_normalized(cartesian_coords):
    spherical_coords = cartesian_to_spherical(cartesian_coords)
    spherical_coords[:, 0] /= np.pi  # Normalize theta to [0, 1]
    spherical_coords[:, 1] /= (2 * np.pi)  # Normalize phi to [0, 1]
    return spherical_coords


def cartesian_to_hemisphere_normalized(cartesian_coords):
    spherical_coords = cartesian_to_spherical(cartesian_coords)
    spherical_coords[:, 0] /= np.pi  # Normalize theta to [0, 1]
    spherical_coords[:, 1] /= np.pi  # Normalize phi to [0, 1], since phi is in [0, pi]
    return spherical_coords

def cartesian_to_disk_orthographic(dirs):
    """
    dirs: (N,3) normalized directions with dirs[:,1] >= 0
    returns: (N,2) with values in [-1,1]
    """
    x = dirs[:,0]
    z = dirs[:,2]
    return (np.stack([x, z], axis=-1) + 1.0) * 0.5

def cartesian_to_disk_lambert(dirs):
    """
    dirs: (N,3) normalized directions with dirs[:,1] >= 0
    returns: (N,2) with values in [-1,1], equal-area mapping
    """
    x = dirs[:,0]
    y = dirs[:,1]
    z = dirs[:,2]
    denom = np.sqrt(1.0 + y)
    u = x / denom
    v = z / denom
    return (np.stack([u, v], axis=-1) + 1.0) * 0.5


def cartesian_to_disks_lambert_sphere(dirs):
    """
    dirs: (N,3) normalized directions on a sphere
    returns: (N,2) with values in [-2,-1] for lower hemisphere, [0,1] for upper hemisphere, equal-area mapping
    """
    x = dirs[:,0]
    y = dirs[:,1]
    z = dirs[:,2]

    lower_hemisphere = y < 0
    y = np.abs(y)

    denom = np.sqrt(1.0 + y)
    u = x / denom
    v = z / denom

    uv_sphere = np.stack([u, v], axis=-1)
    uv_sphere[lower_hemisphere] = uv_sphere[lower_hemisphere] - 1.0

    return uv_sphere

def cartesian_to_octahedral_normalized(dirs):
    """
    Convert Cartesian directions to octahedral normalized coordinates.

    dirs: (N,3) normalized directions on sphere
    returns: (N,2) in [0,1]x[0,1]
    """
    abs_dirs = np.abs(dirs)
    sum_abs = abs_dirs.sum(axis=-1, keepdims=True)
    norm_dirs = dirs / (sum_abs + 1e-8)

    u = norm_dirs[:, 0]
    v = norm_dirs[:, 1]

    # Fold the lower hemisphere
    mask = norm_dirs[:, 2] < 0
    u_old = u[mask].copy()
    v_old = v[mask].copy()
    u[mask] = (1.0 - np.abs(v_old)) * np.sign(u_old)
    v[mask] = (1.0 - np.abs(u_old)) * np.sign(v_old)

    # Normalize to [0, 1]
    u = u * 0.5 + 0.5
    v = v * 0.5 + 0.5

    return np.stack([u, v], axis=-1)


def disk_lambert_to_cartesian(uvs):
    """
    Convert Lambert disk coords to normalized Cartesian vectors.

    uvs: (N,2) array in [0,1]
    returns: (N,3) unit-length directions with y >= 0
    """
    u = uvs[:, 0] * 2.0 - 1.0
    v = uvs[:, 1] * 2.0 - 1.0
    r2 = u*u + v*v
    y = np.clip(1.0 - r2, 0.0, None)
    denom = np.sqrt(1.0 + y)
    x = u * denom
    z = v * denom
    return np.stack([x, y, z], axis=-1)

def disk_orthographic_to_cartesian(uvs):
    """
    Convert orthographic disk coords to normalized Cartesian vectors.

    uvs: (N,2) array in [0,1]
    returns: (N,3) unit-length directions with y >= 0
    """
    u = uvs[:, 0] * 2.0 - 1.0  # Convert from [0,1] to [-1,1]
    v = uvs[:, 1] * 2.0 - 1.0  # Convert from [0,1] to [-1,1]
    
    # For orthographic projection: x = u, z = v, y = sqrt(1 - u^2 - v^2)
    r2 = u*u + v*v
    y = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    
    return np.stack([u, y, v], axis=-1)


def octahedral_to_cartesian(uvs):
    """
    Convert octahedral normalized coordinates back to Cartesian directions.

    uvs: (N,2) array in [0,1]
    returns: (N,3) unit-length directions on sphere
    """
    u = uvs[:, 0] * 2.0 - 1.0  # Convert from [0,1] to [-1,1]
    v = uvs[:, 1] * 2.0 - 1.0  # Convert from [0,1] to [-1,1]

    z = 1.0 - np.abs(u) - np.abs(v)
    mask = z < 0.0
    u_old = u[mask].copy()
    v_old = v[mask].copy()
    u[mask] = (1.0 - np.abs(v_old)) * np.sign(u_old)
    v[mask] = (1.0 - np.abs(u_old)) * np.sign(v_old)
    z[mask] = z[mask]

    vec = np.stack([u, v, z], axis=-1)
    vec = vec / np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec



def cartesian_to_stereographic(dirs, pole_axis=2):
    """
    Stereographic projection from sphere to plane.
    Projects from the north pole (default: +Z axis) onto the equatorial plane.
    
    Args:
        dirs: (N,3) normalized directions on sphere
        pole_axis: which axis is the pole (0=X, 1=Y, 2=Z)
    Returns:
        (N,2) coordinates, no singularities except at the pole
    """
    # Reorder so pole_axis becomes the last dimension
    if pole_axis == 0:
        x, y, z = dirs[:, 1], dirs[:, 2], dirs[:, 0]
    elif pole_axis == 1:
        x, y, z = dirs[:, 0], dirs[:, 2], dirs[:, 1]
    else:  # pole_axis == 2
        x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    
    # Stereographic projection from north pole (z=1)
    # Avoid division by zero at north pole
    denom = 1.0 - z + 1e-8
    u = x / denom
    v = y / denom
    
    return np.stack([u, v], axis=-1)


def cartesian_to_stereographic_bounded(dirs, pole_axis=2, radius=1.0):
    """
    Bounded stereographic projection that maps sphere to a disk of given radius.
    
    Args:
        dirs: (N,3) normalized directions on sphere
        pole_axis: which axis is the pole (0=X, 1=Y, 2=Z)
        radius: radius of the output disk
    Returns:
        (N,2) coordinates in [-radius, radius]
    """
    # Get unbounded stereographic projection
    uv_unbounded = cartesian_to_stereographic(dirs, pole_axis)
    
    # Map to bounded disk using inverse of (r/(1-r)) transformation
    # This maps [0, ∞) to [0, radius)
    r_unbounded = np.linalg.norm(uv_unbounded, axis=-1, keepdims=True)
    r_bounded = r_unbounded / (1.0 + r_unbounded) * radius
    
    # Preserve direction, scale magnitude
    direction = uv_unbounded / (r_unbounded + 1e-8)
    uv_bounded = direction * r_bounded
    
    return uv_bounded


def stereographic_bounded_to_cartesian(uvs, pole_axis=2, radius=1.0):
    """
    Inverse of cartesian_to_stereographic_bounded.
    
    Args:
        uvs: (N,2) coordinates in [-radius, radius]
        pole_axis: which axis was the pole
        radius: radius used in forward mapping
    Returns:
        (N,3) normalized directions on sphere
    """
    # Get bounded radius
    r_bounded = np.linalg.norm(uvs, axis=-1, keepdims=True)
    r_bounded = np.clip(r_bounded, 0, radius - 1e-8)  # Avoid exact boundary
    
    # Map back to unbounded using r/(1-r) transformation
    r_unbounded = r_bounded / (radius - r_bounded + 1e-8)
    
    # Preserve direction, scale magnitude  
    direction = uvs / (r_bounded + 1e-8)
    uv_unbounded = direction * r_unbounded
    
    return stereographic_to_cartesian(uv_unbounded, pole_axis)


def stereographic_to_cartesian(uvs, pole_axis=2):
    """
    Inverse stereographic projection from plane to sphere.
    
    Args:
        uvs: (N,2) coordinates from stereographic projection
        pole_axis: which axis was the pole (0=X, 1=Y, 2=Z)
    Returns:
        (N,3) normalized directions on sphere
    """
    u, v = uvs[:, 0], uvs[:, 1]
    
    # Inverse stereographic projection
    u2_v2 = u*u + v*v
    denom = 1.0 + u2_v2
    
    x = 2.0 * u / denom
    y = 2.0 * v / denom
    z = (u2_v2 - 1.0) / denom
    
    # Reorder back to original coordinate system
    if pole_axis == 0:
        return np.stack([z, x, y], axis=-1)
    elif pole_axis == 1:
        return np.stack([x, z, y], axis=-1)
    else:  # pole_axis == 2
        return np.stack([x, y, z], axis=-1)
    

    
def world_to_local(v, dir):
    eps = 1e-12
    Y = v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)

    # Pick a reference not aligned with Y
    r = np.zeros_like(Y)
    r[:, 0] = 1.0
    ref_mask = np.abs(Y[:, 0]) > 0.9 # if Y dot [1,0,0] > 0.9, it means that Y pretty close to [1,0,0], so we need to pick another reference ([0,1,0])
    r[ref_mask] = np.array([0.0, 1.0, 0.0])

    X = np.cross(r, Y)
    X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + eps)

    Z = np.cross(Y, X)
    Z = Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + eps)

    return np.stack(
        [
            np.sum(dir * X, axis=-1),
            np.sum(dir * Y, axis=-1),
            np.sum(dir * Z, axis=-1)
        ], 
        axis=-1
    )

def local_to_world(v, dir_local):
    eps = 1e-12
    # recompute the same local basis (X,Y,Z) as in world_to_local
    Y = v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)

    # pick a reference vector r not colinear with Y
    r = np.zeros_like(Y)
    r[:, 0] = 1.0
    ref_mask = np.abs(Y[:, 0]) > 0.9
    r[ref_mask] = np.array([0.0, 1.0, 0.0])

    X = np.cross(r, Y)
    X /= np.linalg.norm(X, axis=-1, keepdims=True) + eps

    Z = np.cross(Y, X)
    Z = Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + eps)

    # now dir_local = [dx, dy, dz] in the basis (X, Y, Z)
    # so world = dx*X + dy*Y + dz*Z
    dx = dir_local[:, 0:1]
    dy = dir_local[:, 1:2]
    dz = dir_local[:, 2:3]

    world = dx * X + dy * Y + dz * Z
    return world
