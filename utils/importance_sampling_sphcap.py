from __future__ import annotations

import math

import torch

from utils.transforms_torch import local_to_world_torch, world_to_local_torch

_MAX_DISTANCE_ERROR_PREFIX = "[ImportanceSampling][MaxDistance]"
_CAP_PARAM_THETA = "theta"
_CAP_PARAM_EQUAL_AREA = "equal_area_square"
_CAP_PARAM_DISK_CONCENTRIC = "disk_concentric"
_PROPOSAL_DOMAIN_SPHCAP = "sphcap"
_PROPOSAL_DOMAIN_PERSPECTIVE = "perspective"
_CAP_PARAM_ALIASES = {
    "theta": _CAP_PARAM_THETA,
    "sphcap": _CAP_PARAM_THETA,
    "theta_norm": _CAP_PARAM_THETA,
    "theta_over_theta_c": _CAP_PARAM_THETA,
    "equal_area": _CAP_PARAM_EQUAL_AREA,
    "equal_area_square": _CAP_PARAM_EQUAL_AREA,
    "square_equal_area": _CAP_PARAM_EQUAL_AREA,
    "area": _CAP_PARAM_EQUAL_AREA,
    "disk_concentric": _CAP_PARAM_DISK_CONCENTRIC,
    "concentric": _CAP_PARAM_DISK_CONCENTRIC,
    "shirley": _CAP_PARAM_DISK_CONCENTRIC,
    "shirley_lambert": _CAP_PARAM_DISK_CONCENTRIC,
}
_PROPOSAL_DOMAIN_ALIASES = {
    "sphcap": _PROPOSAL_DOMAIN_SPHCAP,
    "cap": _PROPOSAL_DOMAIN_SPHCAP,
    "spherical_cap": _PROPOSAL_DOMAIN_SPHCAP,
    "perspective": _PROPOSAL_DOMAIN_PERSPECTIVE,
    "persp": _PROPOSAL_DOMAIN_PERSPECTIVE,
}


def normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / torch.norm(v, dim=-1, keepdim=True).clamp(min=eps)


def resolve_cap_parameterization(value, *, default: str = _CAP_PARAM_THETA) -> str:
    key = str(default).strip().lower()
    default_norm = _CAP_PARAM_ALIASES.get(key, _CAP_PARAM_THETA)
    if value is None:
        return default_norm
    key = str(value).strip().lower()
    if key in _CAP_PARAM_ALIASES:
        return _CAP_PARAM_ALIASES[key]
    raise ValueError(
        f"Unsupported cap_parameterization '{value}'. "
        "Expected one of {'theta', 'equal_area_square', 'disk_concentric'}."
    )


def resolve_proposal_domain(value, *, default: str = _PROPOSAL_DOMAIN_SPHCAP) -> str:
    key = str(default).strip().lower()
    default_norm = _PROPOSAL_DOMAIN_ALIASES.get(key, _PROPOSAL_DOMAIN_SPHCAP)
    if value is None:
        return default_norm
    key = str(value).strip().lower()
    if key in _PROPOSAL_DOMAIN_ALIASES:
        return _PROPOSAL_DOMAIN_ALIASES[key]
    raise ValueError(
        f"Unsupported proposal_domain '{value}'. "
        "Expected one of {'sphcap', 'perspective'}."
    )


def _broadcast_center(center: torch.Tensor, n: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    center_t = center.to(device=device, dtype=dtype)
    if center_t.ndim == 1:
        center_t = center_t.unsqueeze(0)
    if center_t.shape[0] == 1:
        center_t = center_t.expand(n, -1)
    elif center_t.shape[0] != n:
        raise ValueError(f"Center batch mismatch: got {center_t.shape[0]} entries for n={n}.")
    return center_t


def _broadcast_axis(axis: torch.Tensor, n: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    axis_t = axis.to(device=device, dtype=dtype)
    if axis_t.ndim == 1:
        axis_t = axis_t.unsqueeze(0)
    if axis_t.shape[0] == 1:
        axis_t = axis_t.expand(n, -1)
    elif axis_t.shape[0] != n:
        raise ValueError(f"Axis batch mismatch: got {axis_t.shape[0]} entries for n={n}.")
    return axis_t


def _broadcast_theta_c(theta_c: torch.Tensor, n: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    theta_t = theta_c.to(device=device, dtype=dtype)
    if theta_t.ndim == 0:
        theta_t = theta_t.unsqueeze(0)
    theta_t = theta_t.reshape(-1)
    if theta_t.shape[0] == 1:
        theta_t = theta_t.expand(n)
    elif theta_t.shape[0] != n:
        raise ValueError(f"theta_c batch mismatch: got {theta_t.shape[0]} entries for n={n}.")
    return theta_t


def _broadcast_scalar_param(value, n: int, *, dtype: torch.dtype, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        out = value.to(device=device, dtype=dtype)
        if out.ndim == 0:
            out = out.unsqueeze(0)
        out = out.reshape(-1)
        if out.shape[0] == 1:
            out = out.expand(n)
        elif out.shape[0] != n:
            raise ValueError(f"{name} batch mismatch: got {out.shape[0]} entries for n={n}.")
        return out
    return torch.full((n,), float(value), device=device, dtype=dtype)


def theta_c_from_point(point: torch.Tensor, center: torch.Tensor, radius: float | torch.Tensor) -> torch.Tensor:
    n = int(point.shape[0])
    center_t = _broadcast_center(center, n, dtype=point.dtype, device=point.device)
    radius_t = _broadcast_scalar_param(radius, n, dtype=point.dtype, device=point.device, name="radius")
    dist = torch.norm(point - center_t, dim=-1).clamp(min=1e-12)
    ratio = (radius_t / dist).clamp(max=1.0)
    return torch.asin(ratio)


def cap_jacobian(theta: torch.Tensor, theta_c: torch.Tensor) -> torch.Tensor:
    return (torch.sin(theta) * theta_c * (2.0 * torch.pi)).clamp(min=1e-12)


def _square_to_disk_concentric(uv01: torch.Tensor) -> torch.Tensor:
    """Shirley/Chiu concentric square->disk. uv01 in [0,1]^2 -> disk in [-1,1]^2.

    Area-preserving up to a constant factor (square area 1 -> disk area pi),
    so the Jacobian d(disk)/d(uv) = pi when integrated over [0,1]^2.
    """
    a = 2.0 * uv01[..., 0] - 1.0
    b = 2.0 * uv01[..., 1] - 1.0
    abs_a = a.abs()
    abs_b = b.abs()
    a_dom = abs_a >= abs_b
    origin = (abs_a < 1e-12) & (abs_b < 1e-12)

    ones = torch.ones_like(a)
    safe_a = torch.where(a_dom & ~origin, a, ones)
    safe_b = torch.where((~a_dom) & ~origin, b, ones)

    r = torch.where(a_dom, a, b)
    phi = torch.where(
        a_dom,
        (math.pi / 4.0) * (b / safe_a),
        (math.pi / 2.0) - (math.pi / 4.0) * (a / safe_b),
    )
    x = torch.where(origin, torch.zeros_like(r), r * torch.cos(phi))
    y = torch.where(origin, torch.zeros_like(r), r * torch.sin(phi))
    return torch.stack([x, y], dim=-1)


def _disk_to_square_concentric(disk_uv: torch.Tensor) -> torch.Tensor:
    """Inverse Shirley/Chiu concentric disk->square. disk in [-1,1]^2 -> uv01 in [0,1]^2.

    Derivation. In the x-dominant region (|a| >= |b|) the forward map gives
    ``r = a``, ``phi = (pi/4)*(b/a)``, ``x = a cos phi``, ``y = a sin phi``,
    with ``phi in [-pi/4, pi/4]``. From (x, y) we recover ``a = copysign(r, x)``
    (since cos(phi) > 0). The angle ``phi`` is *not* simply ``atan2(y, x)`` —
    that flips by pi when ``a < 0``. The correct branch is
    ``phi = atan2(sign(x)*y, |x|)``, which always lands in [-pi/4, pi/4].
    Then ``b = r_signed * (4/pi) * phi``. Symmetric for the y-dominant case.
    """
    x = disk_uv[..., 0]
    y = disk_uv[..., 1]
    abs_x = x.abs()
    abs_y = y.abs()
    x_dom = abs_x >= abs_y
    origin = (abs_x < 1e-12) & (abs_y < 1e-12)

    r2 = x * x + y * y
    r = torch.sqrt(r2.clamp(min=0.0))
    r_signed_x = torch.copysign(r, x)
    r_signed_y = torch.copysign(r, y)

    sign_x = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    sign_y = torch.where(y >= 0.0, torch.ones_like(y), -torch.ones_like(y))

    ones_x = torch.ones_like(abs_x)
    ones_y = torch.ones_like(abs_y)
    safe_abs_x = torch.where(x_dom & ~origin, abs_x, ones_x)
    safe_abs_y = torch.where((~x_dom) & ~origin, abs_y, ones_y)

    a_x = r_signed_x
    b_x = r_signed_x * (4.0 / math.pi) * torch.atan2(sign_x * y, safe_abs_x)
    b_y = r_signed_y
    a_y = r_signed_y * (4.0 / math.pi) * torch.atan2(sign_y * x, safe_abs_y)

    a = torch.where(x_dom, a_x, a_y)
    b = torch.where(x_dom, b_x, b_y)
    a = torch.where(origin, torch.zeros_like(a), a)
    b = torch.where(origin, torch.zeros_like(b), b)
    return torch.stack([(a + 1.0) * 0.5, (b + 1.0) * 0.5], dim=-1)


def cap_uv_jacobian(
    uv01: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    parameterization: str = _CAP_PARAM_THETA,
) -> torch.Tensor:
    n = int(uv01.shape[0])
    theta_t = _broadcast_theta_c(theta_c, n, dtype=uv01.dtype, device=uv01.device)
    param = resolve_cap_parameterization(parameterization)
    if param == _CAP_PARAM_THETA:
        theta = uv01[:, 0] * theta_t
        return cap_jacobian(theta, theta_t)
    if param == _CAP_PARAM_EQUAL_AREA:
        return ((1.0 - torch.cos(theta_t)).clamp(min=1e-12) * (2.0 * torch.pi)).clamp(min=1e-12)
    if param == _CAP_PARAM_DISK_CONCENTRIC:
        return ((1.0 - torch.cos(theta_t)).clamp(min=1e-12) * (2.0 * torch.pi)).clamp(min=1e-12)
    raise RuntimeError(f"Unhandled cap parameterization '{param}'.")


def cap_uv_to_dir(
    uv01: torch.Tensor,
    axis: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    parameterization: str = _CAP_PARAM_THETA,
) -> torch.Tensor:
    n = int(uv01.shape[0])
    axis_t = _broadcast_axis(axis, n, dtype=uv01.dtype, device=uv01.device)
    theta_t = _broadcast_theta_c(theta_c, n, dtype=uv01.dtype, device=uv01.device)
    param = resolve_cap_parameterization(parameterization)

    if param == _CAP_PARAM_DISK_CONCENTRIC:
        disk_uv = _square_to_disk_concentric(uv01)
        cos_theta_c = torch.cos(theta_t).clamp(-1.0, 1.0)
        return disk_to_cap_dir(disk_uv, axis_t, cos_theta_c)

    if param == _CAP_PARAM_THETA:
        theta = uv01[:, 0] * theta_t
    elif param == _CAP_PARAM_EQUAL_AREA:
        u_area = uv01[:, 0].clamp(0.0, 1.0)
        cos_theta_c = torch.cos(theta_t).clamp(-1.0, 1.0)
        cos_theta = 1.0 - u_area * (1.0 - cos_theta_c)
        theta = torch.arccos(torch.clamp(cos_theta, -1.0, 1.0))
    else:
        raise RuntimeError(f"Unhandled cap parameterization '{param}'.")
    phi = uv01[:, 1] * (2.0 * torch.pi)
    sin_theta = torch.sin(theta)
    local_dir = torch.stack(
        [sin_theta * torch.cos(phi), torch.cos(theta), sin_theta * torch.sin(phi)],
        dim=-1,
    )
    world_dir = local_to_world_torch(normalize(axis_t), local_dir)
    return normalize(world_dir)


def cap_dir_to_uv(
    dirs_world: torch.Tensor,
    axis: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    parameterization: str = _CAP_PARAM_THETA,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(dirs_world.shape[0])
    axis_t = _broadcast_axis(axis, n, dtype=dirs_world.dtype, device=dirs_world.device)
    theta_t = _broadcast_theta_c(theta_c, n, dtype=dirs_world.dtype, device=dirs_world.device)
    param = resolve_cap_parameterization(parameterization)

    dirs_t = normalize(dirs_world)
    local_dir = world_to_local_torch(normalize(axis_t), dirs_t)

    cos_theta = torch.clamp(local_dir[:, 1], -1.0, 1.0)
    # Use atan2(sin, cos) for better numerical stability near theta ~= 0.
    # arccos(cos_theta) can collapse small but non-zero angles to exactly 0
    # when cos_theta rounds to 1.0 in float32, which destabilizes theta-space PDFs.
    sin_theta = torch.sqrt(
        (local_dir[:, 0] * local_dir[:, 0]) + (local_dir[:, 2] * local_dir[:, 2])
    ).clamp(min=0.0, max=1.0)
    theta = torch.atan2(sin_theta, cos_theta)
    phi = torch.atan2(local_dir[:, 2], local_dir[:, 0])
    phi = torch.where(phi < 0.0, phi + (2.0 * torch.pi), phi)

    theta_c_safe = theta_t.clamp(min=1e-8)
    if param == _CAP_PARAM_DISK_CONCENTRIC:
        cos_theta_c = torch.cos(theta_t).clamp(-1.0, 1.0)
        one_minus_c = (1.0 - cos_theta_c).clamp(min=1e-12)
        r = torch.sqrt(((1.0 - cos_theta) / one_minus_c).clamp(min=0.0, max=1.0))
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        disk_uv = torch.stack([r * cos_phi, r * sin_phi], dim=-1)
        uv01 = _disk_to_square_concentric(disk_uv)
        inside = (
            (theta <= (theta_t + 1e-6))
            & (uv01.amin(dim=-1) >= -1e-5)
            & (uv01.amax(dim=-1) <= 1.0 + 1e-5)
        )
        return uv01.clamp(0.0, 1.0), theta, inside

    if param == _CAP_PARAM_THETA:
        u_theta = theta / theta_c_safe
    elif param == _CAP_PARAM_EQUAL_AREA:
        cos_theta_c = torch.cos(theta_t).clamp(-1.0, 1.0)
        denom = (1.0 - cos_theta_c).clamp(min=1e-8)
        u_theta = (1.0 - cos_theta) / denom
    else:
        raise RuntimeError(f"Unhandled cap parameterization '{param}'.")
    u_phi = phi / (2.0 * torch.pi)
    uv01 = torch.stack([u_theta, u_phi], dim=-1)
    inside = theta <= (theta_t + 1e-6)
    return uv01, theta, inside


def perspective_half_extent_from_theta_c(
    theta_c: torch.Tensor,
    radius: float,
    *,
    perspective_scale: float = 1.0,
) -> torch.Tensor:
    """Half-extent of a perspective image plane that exactly fits the sphere silhouette."""
    _ = radius
    return torch.tan(theta_c).clamp(min=1e-6) * float(perspective_scale)


def perspective_uv_to_dir(
    uv01: torch.Tensor,
    axis: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    radius: float,
    perspective_scale: float = 1.0,
) -> torch.Tensor:
    n = int(uv01.shape[0])
    axis_t = _broadcast_axis(axis, n, dtype=uv01.dtype, device=uv01.device)
    theta_t = _broadcast_theta_c(theta_c, n, dtype=uv01.dtype, device=uv01.device)

    half_extent = perspective_half_extent_from_theta_c(theta_t, radius, perspective_scale=perspective_scale)

    x = (uv01[:, 0] - 0.5) * (2.0 * half_extent)
    z = (uv01[:, 1] - 0.5) * (2.0 * half_extent)
    local = torch.stack([x, torch.ones_like(x), z], dim=-1)
    local = normalize(local)
    world = local_to_world_torch(normalize(axis_t), local)
    return normalize(world)


def perspective_dir_to_uv(
    dirs_world: torch.Tensor,
    axis: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    radius: float,
    perspective_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(dirs_world.shape[0])
    axis_t = _broadcast_axis(axis, n, dtype=dirs_world.dtype, device=dirs_world.device)
    theta_t = _broadcast_theta_c(theta_c, n, dtype=dirs_world.dtype, device=dirs_world.device)

    dirs_t = normalize(dirs_world)
    local = world_to_local_torch(normalize(axis_t), dirs_t)

    half_extent = perspective_half_extent_from_theta_c(theta_t, radius, perspective_scale=perspective_scale)

    local_y = local[:, 1]
    valid_y = local_y > 1e-8
    inv_y = torch.where(valid_y, 1.0 / local_y.clamp(min=1e-8), torch.zeros_like(local_y))
    x = local[:, 0] * inv_y
    z = local[:, 2] * inv_y

    u = (x / (2.0 * half_extent)) + 0.5
    v = (z / (2.0 * half_extent)) + 0.5
    uv01 = torch.stack([u, v], dim=-1)

    inside = (
        valid_y
        & (x.abs() <= (half_extent + 1e-6))
        & (z.abs() <= (half_extent + 1e-6))
    )
    return uv01, inside


def perspective_uv_jacobian(
    uv01: torch.Tensor,
    theta_c: torch.Tensor,
    *,
    radius: float,
    perspective_scale: float = 1.0,
) -> torch.Tensor:
    n = int(uv01.shape[0])
    theta_t = _broadcast_theta_c(theta_c, n, dtype=uv01.dtype, device=uv01.device)

    half_extent = perspective_half_extent_from_theta_c(theta_t, radius, perspective_scale=perspective_scale)

    x = (uv01[:, 0] - 0.5) * (2.0 * half_extent)
    z = (uv01[:, 1] - 0.5) * (2.0 * half_extent)
    r2 = (x * x) + 1.0 + (z * z)
    d_omega_dxdz = 1.0 / (r2 * torch.sqrt(r2).clamp(min=1e-12))
    jac = d_omega_dxdz * (2.0 * half_extent) * (2.0 * half_extent)
    return jac.clamp(min=1e-12)


def disk_to_cap_dir(uv_disk: torch.Tensor, axis: torch.Tensor, cos_theta_c: torch.Tensor) -> torch.Tensor:
    n = int(uv_disk.shape[0])

    axis_t = _broadcast_axis(axis, n, dtype=uv_disk.dtype, device=uv_disk.device)
    cos_theta_c_t = _broadcast_theta_c(cos_theta_c, n, dtype=uv_disk.dtype, device=uv_disk.device)

    sqr_radius = torch.sum(uv_disk ** 2, dim=-1)
    cosTheta = 1.0 - sqr_radius * (1.0 - cos_theta_c_t)

    # Numerically stable: sinTheta/radius = sqrt((1-c)(2 - r²(1-c)))
    # avoids the 0/0 singularity of sinTheta * uv / |uv| at the disk center.
    one_minus_c = (1.0 - cos_theta_c_t).clamp(min=0.0)
    sinTheta_over_r = torch.sqrt((one_minus_c * (2.0 - sqr_radius * one_minus_c)).clamp(min=0.0))

    local_dir = torch.stack([
        sinTheta_over_r * uv_disk[..., 0],
        cosTheta,
        sinTheta_over_r * uv_disk[..., 1],
    ], dim=-1).reshape(-1, 3)

    world_dir = local_to_world_torch(normalize(axis_t), local_dir)
    return normalize(world_dir)


def build_condition(
    point: torch.Tensor,
    center: torch.Tensor,
    *,
    max_distance: float | torch.Tensor,
    include_theta_c: bool,
    theta_c: torch.Tensor | None = None,
    enforce_max_distance: bool = True,
    tol_scale: float = 1e-5,
) -> torch.Tensor:
    n = int(point.shape[0])
    center_t = _broadcast_center(center, n, dtype=point.dtype, device=point.device)
    max_dist_t = _broadcast_scalar_param(
        max_distance,
        n,
        dtype=point.dtype,
        device=point.device,
        name="max_distance",
    )
    if bool(torch.any(max_dist_t <= 0.0)):
        bad = float(max_dist_t.min().item())
        raise ValueError(f"max_distance must be > 0 for importance sampling, got {bad}.")
    dist = torch.norm(point - center_t, dim=-1)

    tol = torch.maximum(
        torch.full((n,), 1e-6, device=point.device, dtype=point.dtype),
        max_dist_t * float(tol_scale),
    )
    outside_mask = dist > (max_dist_t + tol)
    if enforce_max_distance and bool(torch.any(outside_mask)):
        outside_count = int(outside_mask.sum().item())
        finite_dist = dist[torch.isfinite(dist)]
        max_obs = float(finite_dist.max().item()) if finite_dist.numel() > 0 else float("nan")
        bad_idx = int(torch.nonzero(outside_mask, as_tuple=False)[0, 0].item())
        bad_point = point[bad_idx].detach().cpu().numpy().tolist()
        bad_max_dist = float(max_dist_t[bad_idx].item())
        bad_tol = float(tol[bad_idx].item())
        raise RuntimeError(
            f"{_MAX_DISTANCE_ERROR_PREFIX} Query point exceeds trained max_distance support. "
            f"outside={outside_count}/{n}, max_observed_distance={max_obs:.6f}, "
            f"max_distance={bad_max_dist:.6f}, tolerance={bad_tol:.6g}, sample_point={bad_point}"
        )

    condition = (point - center_t) / max_dist_t[:, None]
    if include_theta_c:
        if theta_c is None:
            raise ValueError("theta_c must be provided when include_theta_c=True.")
        theta_t = _broadcast_theta_c(theta_c, n, dtype=point.dtype, device=point.device)
        theta_c_norm = (theta_t / (0.5 * torch.pi)).clamp(0.0, 1.0)
        condition = torch.cat([condition, theta_c_norm[:, None]], dim=-1)
    return condition
