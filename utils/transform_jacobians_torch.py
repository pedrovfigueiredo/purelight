import torch

def disk_lambert_to_cartesian_K_torch(shape, device=None, dtype=None):
    if dtype is None:
        dtype = torch.get_default_dtype()
    return torch.full(shape, 2.0 * 4.0, device=device, dtype=dtype)

def disk_orthographic_to_cartesian_K_torch(shape, device=None, dtype=None):
    if dtype is None:
        dtype = torch.get_default_dtype()
    return torch.full(shape, 4.0, device=device, dtype=dtype)


def spherical_to_cartesian_K_torch(spherical_coords: torch.Tensor) -> torch.Tensor:
    theta = spherical_coords[..., 0]
    return 2.0 * torch.pi * torch.pi * torch.sin(theta)


def spherical_normalized_to_cartesian_K_torch(normalized_sph_coords: torch.Tensor) -> torch.Tensor:
    """
    normalized_sph_coords[..., 0] in [0,1] -> theta in [0, pi]
    normalized_sph_coords[..., 1] in [0,1] -> phi   in [0, 2*pi]
    Reutiliza spherical_to_cartesian_K_torch.
    """
    scales = torch.tensor([torch.pi, 2.0 * torch.pi],
                          device=normalized_sph_coords.device,
                          dtype=normalized_sph_coords.dtype)
    sph = normalized_sph_coords * scales
    return spherical_to_cartesian_K_torch(sph)


def cartesian_to_spherical_pos_K_torch(uv_position: torch.Tensor, radius) -> torch.Tensor:
    """
    uv_position[..., 0] = theta (em [0, pi])
    K = r^2 * (pi^2/2) * sin(theta)
    """
    r2 = torch.as_tensor(radius, device=uv_position.device, dtype=uv_position.dtype) ** 2
    theta = uv_position[..., 0]
    return r2 * (2.0 * torch.pi * torch.pi) * torch.sin(theta)


def cartesian_to_spherical_normalized_pos_K_torch(uv_position: torch.Tensor, radius) -> torch.Tensor:
    """
    uv_position normalizado em [-1, 1] nas duas dimensões.
    Converte para [0,1], depois para [0,pi]x[0,2pi], e aplica a K acima.
    """
    # [-1,1] -> [0,1]
    uv01 = (uv_position + 1.0) / 2.0
    scales = torch.tensor([torch.pi, 2.0 * torch.pi],
                          device=uv01.device,
                          dtype=uv01.dtype)
    sph = uv01 * scales
    return cartesian_to_spherical_pos_K_torch(sph, radius)


def cartesian_to_octahedral_normalized_pos_K_torch(n_shell: torch.Tensor, radius) -> torch.Tensor:
    """
    n_shell: (..., 3) direções unitárias.
    K = 4 * r^2 * (|nx| + |ny| + |nz|)^3
    """
    r2 = torch.as_tensor(radius, device=n_shell.device, dtype=n_shell.dtype) ** 2
    s = torch.abs(n_shell).sum(dim=-1)  # assume unit norm
    return 4.0 * r2 * (s ** 3)
