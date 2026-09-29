import numpy as np

def disk_lambert_to_cartesian_K(shape):
    return 2.0 * 4.0 * np.ones(shape)

def disk_orthographic_to_cartesian_K(shape):
    return 4.0 * np.ones(shape)

def spherical_to_cartesian_K(spherical_coords):
    return 2.0 * np.pi * np.pi * np.sin((spherical_coords)[:, 0])

def spherical_normalized_to_cartesian_K(normalized_sph_coords):
    return spherical_to_cartesian_K(normalized_sph_coords * np.array([np.pi, 2 * np.pi]))

def cartesian_to_spherical_pos_K(uv_position, radius):
    return (radius*radius) * (2 * np.pi*np.pi) * np.sin(uv_position[:, 0])

def cartesian_to_spherical_normalized_pos_K(uv_position, radius):
    return cartesian_to_spherical_pos_K((uv_position + 1) / 2 * np.array([np.pi, 2*np.pi]), radius)

def cartesian_to_octahedral_normalized_pos_K(n_shell, radius):
    s = np.abs(n_shell).sum(axis=1)  # n_shell must be unit-length
    return 4.0 * (radius**2) * (s**3)