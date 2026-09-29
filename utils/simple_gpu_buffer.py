"""
Simple GPU buffer for online training data generation.

This module provides a SimpleGPUBuffer class that generates training data
directly on GPU using Mitsuba, avoiding CPU transfers.
"""
import time
import numpy as np
import torch
import mitsuba as mi

from utils.utils import (
    compute_ray_sphere_intersection_torch,
    map_positions_to_uv_torch,
    map_world_dirs_to_uv_torch,
    resolve_online_sample_scheme,
    resolve_dir_frame_mode,
    sample_initial_ray_and_L,
    trace_nonzero_miss_rays_torch,
)


class SimpleGPUBuffer:
    """
    Simple per-GPU buffer for online training data.
    
    When buffer is depleted, generates new batch using Mitsuba directly on GPU.
    All data stays on GPU - no CPU transfers! Mitsuba GPU → PyTorch GPU directly.
    """
    
    def __init__(
        self,
        scene,
        capacity: int,
        device: torch.device,
        sphere_center: torch.Tensor,
        sphere_radius: float,
        bbox_min: torch.Tensor,
        bbox_max: torch.Tensor,
        bbox_min_lum: torch.Tensor | None = None,
        bbox_max_lum: torch.Tensor | None = None,
        coords_pos: str = "spherical",
        coords_dir: str = "spherical",
        dir_world_space: bool = False,
        dir_frame_mode: str = "shell",
        track_prim_info: bool = False,
        disable_rr: bool = False,
        max_depth: int = -1,
        rr_depth: int = 5,
        online_sample_scheme: str | None = None,
        log_refill_progress: bool = True,
        log_refill_every: int = 16,
        log_prefix: str = "[GPUBuffer]",
    ):
        """
        Args:
            scene: Mitsuba scene object
            capacity: Number of samples to generate per refill
            device: torch device (cuda:0, cuda:1, etc.)
            sphere_center: Center of bounding sphere (3,)
            sphere_radius: Radius of bounding sphere
            bbox_min: Minimum corner of bbox for normalization (3,)
            bbox_max: Maximum corner of bbox for normalization (3,)
            bbox_min_lum: Minimum corner of luminaire bbox for conditioning (3,)
            bbox_max_lum: Maximum corner of luminaire bbox for conditioning (3,)
            coords_pos: Position coordinate system ('spherical', 'octahedral', etc.)
            coords_dir: Direction coordinate system ('spherical', 'octahedral', etc.)
            dir_world_space: If True, keep directions in world space (skip local-frame transform)
            dir_frame_mode: Local frame used when dir_world_space=False:
                - 'shell': shell-centered frame (legacy behavior)
                - 'mesh_normal': local frame aligned to luminaire surface normal
            track_prim_info: If True, track primitive indices for UV atlas mapping
            max_depth: Maximum transport depth for online light tracing (-1 for unlimited)
            rr_depth: Russian roulette depth threshold for online light tracing
            online_sample_scheme: 'rejection_sampling' forces rr_depth=1 to match
                the original count-based sampler; 'thp_weighted' uses rr_depth.
        """
        self.scene = scene
        self.capacity = capacity
        self.device = device
        self.sphere_center = sphere_center.to(device)
        self.sphere_radius = sphere_radius
        self.bbox_min = bbox_min.to(device)
        self.bbox_max = bbox_max.to(device)
        self.bbox_min_lum = (bbox_min_lum if bbox_min_lum is not None else bbox_min).to(device)
        self.bbox_max_lum = (bbox_max_lum if bbox_max_lum is not None else bbox_max).to(device)
        self.coords_pos = coords_pos
        self.coords_dir = coords_dir
        self.dir_world_space = bool(dir_world_space)
        self.dir_frame_mode = resolve_dir_frame_mode(dir_frame_mode, default="shell")
        self.track_prim_info = bool(track_prim_info)
        self.disable_rr = bool(disable_rr)
        self.max_depth = int(max_depth)
        self.online_sample_scheme = resolve_online_sample_scheme(online_sample_scheme)
        self.use_thp_weighted = self.online_sample_scheme == "thp_weighted"
        self.rr_depth = 1 if self.online_sample_scheme == "rejection_sampling" else int(rr_depth)
        self.log_refill_progress = bool(log_refill_progress)
        self.log_refill_every = max(int(log_refill_every), 1)
        self.log_prefix = str(log_prefix)
        self.refill_count = 0
        
        # Create sampler (Mitsuba manages this)
        self.sampler = mi.load_dict({"type": "independent", "sample_count": 1})
        
        # Buffer storage (on GPU)
        self.buffer_pos = None  # 3D positions
        self.buffer_pos_lum = None  # 3D luminaire positions normalized to [-1, 1]
        self.buffer_pos_lum_world = None  # 3D luminaire positions (world)
        self.buffer_pos_uv = None  # 2D UV positions
        self.buffer_pos_dir = None  # 3D position directions (normalized)
        self.buffer_dir = None  # 2D directions
        self.buffer_dir_3d = None  # 3D directions (world)
        self.buffer_normal_lum = None  # Surface normal at luminaire hit (world)
        self.buffer_weight = None  # Scalar photon power/weight
        self.buffer_ch_mask = None
        # Primitive info (for UV atlas mapping)
        self.buffer_prim_idx = None  # (N,) int32 - primitive index within shape
        self.buffer_shape_idx = None  # (N,) int32 - shape index in scene
        self.buffer_idx = 0
        self.buffer_size = 0
        
        # Stats
        self.total_generated = 0
        self.L_running_mean = torch.zeros(3, device=device, dtype=torch.float64)
        self.L_running_count = torch.zeros(3, device=device, dtype=torch.int64)

    def _map_directions(self, ray_dir_world: torch.Tensor, ray_pos_shell: torch.Tensor, normal_lum_world: torch.Tensor) -> torch.Tensor:
        """Map world directions to configured 2D direction coordinates."""
        return map_world_dirs_to_uv_torch(
            ray_dir_world=ray_dir_world,
            coords_dir=self.coords_dir,
            dir_world_space=self.dir_world_space,
            dir_frame_mode=self.dir_frame_mode,
            ray_pos_shell=ray_pos_shell,
            shell_center=self.sphere_center,
            normal_world=normal_lum_world,
        )
        
    def refill_buffer(self):
        """Generate new batch of training samples using Mitsuba on GPU"""
        self.refill_count += 1
        should_log = self.log_refill_progress and (
            self.refill_count == 1 or (self.refill_count % self.log_refill_every) == 0
        )
        t_refill_start = time.time() if should_log else None

        # Reseed sampler
        self.sampler.seed(np.random.randint(2**31 - 1), self.capacity // 3)

        t_sample_start = time.time() if should_log else None
        # Generate initial rays and radiance
        ray, L0, init_prim_idx, init_shape_idx = sample_initial_ray_and_L(
            self.scene, self.sampler
        )
        if should_log:
            t_after_sample = time.time()
            print(
                f"{self.log_prefix} Refill {self.refill_count}: sampled emitter rays in "
                f"{t_after_sample - t_sample_start:.3f}s"
            )

        t_trace_start = time.time() if should_log else None
        # Trace rays to get final positions/directions with non-zero radiance
        # Use GPU-native version that returns PyTorch tensors directly
        result = trace_nonzero_miss_rays_torch(
            self.scene,
            self.sampler,
            ray,
            initial_L=L0,
            max_depth=self.max_depth,
            rr_depth=self.rr_depth,
            active=True,
            device=self.device,
            quiet=True,
            return_normal=True,
            disable_rr=self.disable_rr,
            initial_prim_idx=init_prim_idx,
            initial_shape_idx=init_shape_idx,
        )
        if should_log:
            t_after_trace = time.time()
            print(
                f"{self.log_prefix} Refill {self.refill_count}: traced transport in "
                f"{t_after_trace - t_trace_start:.3f}s"
            )

        # Unpack results based on what was returned
        L, pos, dir_vec, ch_mask, normal, prim_idx, shape_idx = result
        
        # Update running L statistics
        self._update_L_stats(L, ch_mask)
        
        # Preserve last geometry intersection for conditioning
        pos_lum = pos
        pos_lum_world = pos_lum
        bbox_span = self.bbox_max_lum - self.bbox_min_lum
        bbox_span = torch.where(bbox_span == 0, torch.ones_like(bbox_span), bbox_span)
        pos_lum_01 = (pos_lum - self.bbox_min_lum) / bbox_span
        pos_lum_01 = torch.clamp(pos_lum_01, 0.0, 1.0)
        pos_lum_norm = pos_lum_01 * 2.0 - 1.0

        t_max = compute_ray_sphere_intersection_torch(
            pos, dir_vec, self.sphere_center, self.sphere_radius, return_first_intersection=False
        )
        valid_rays = torch.isfinite(t_max) & (t_max > 0)
        
        if not valid_rays.any():
            print(f"{self.log_prefix} Warning: No valid rays after sphere intersection!")
            return
        
        pos = pos[valid_rays]
        dir_vec = dir_vec[valid_rays]
        normal = normal[valid_rays]
        photon_weight = L[valid_rays] if self.use_thp_weighted else None
        t_max = t_max[valid_rays]
        ch_mask = ch_mask[valid_rays]
        pos_lum_norm = pos_lum_norm[valid_rays]
        pos_lum_world = pos_lum_world[valid_rays]
        if self.track_prim_info and prim_idx is not None:
            prim_idx = prim_idx[valid_rays]
            shape_idx = shape_idx[valid_rays]
        
        # Move to sphere surface
        pos = pos + t_max.unsqueeze(-1) * dir_vec
        dir_vec = -dir_vec  # Flip to point inward
        dir_vec = dir_vec / (torch.norm(dir_vec, dim=-1, keepdim=True) + 1e-12)
        normal = normal / (torch.norm(normal, dim=-1, keepdim=True) + 1e-12)

        # Drop photons whose flipped dir is misaligned with the inward radial.
        # Ray-sphere math can return the entry root for grazing/edge-case photons,
        # leaving dir·localY < 0; the downstream UV mapper raises in that case.
        localY_check = self.sphere_center - pos
        localY_check = localY_check / (torch.norm(localY_check, dim=-1, keepdim=True) + 1e-12)
        aligned_rays = torch.sum(dir_vec * localY_check, dim=-1) >= 0.0
        n_dropped = int((~aligned_rays).sum().item())
        if n_dropped > 0:
            print(
                f"{self.log_prefix} Refill {self.refill_count}: dropped {n_dropped}/"
                f"{aligned_rays.numel()} misaligned photons"
            )
        if not aligned_rays.any():
            print(f"{self.log_prefix} Warning: No aligned rays after sphere mapping!")
            return
        if n_dropped > 0:
            pos = pos[aligned_rays]
            dir_vec = dir_vec[aligned_rays]
            normal = normal[aligned_rays]
            ch_mask = ch_mask[aligned_rays]
            pos_lum_norm = pos_lum_norm[aligned_rays]
            pos_lum_world = pos_lum_world[aligned_rays]
            if photon_weight is not None:
                photon_weight = photon_weight[aligned_rays]
            if self.track_prim_info and prim_idx is not None:
                prim_idx = prim_idx[aligned_rays]
                shape_idx = shape_idx[aligned_rays]

        # Transform positions and directions using existing utility functions
        pos_2d_uv = map_positions_to_uv_torch(self.sphere_center, pos, self.coords_pos)
        dir_2d = self._map_directions(
            ray_dir_world=dir_vec,
            ray_pos_shell=pos,
            normal_lum_world=normal,
        )
        
        # Compute normalized 3D positions (for conditional_2D mode)
        pos_normalized = (pos - self.bbox_min) / (self.bbox_max - self.bbox_min)
        pos_normalized = pos_normalized * 2.0 - 1.0  # Scale to [-1, 1]
        
        # Compute position directions (normalized vectors from sphere center)
        pos_dir = pos - self.sphere_center
        pos_dir = pos_dir / torch.norm(pos_dir, dim=-1, keepdim=True)
        
        # Store in buffer
        self.buffer_pos = pos_normalized  # 3D normalized positions
        self.buffer_pos_lum = pos_lum_norm  # 3D luminaire positions normalized to [-1, 1]
        self.buffer_pos_lum_world = pos_lum_world  # 3D luminaire positions (world)
        self.buffer_pos_uv = pos_2d_uv  # 2D UV positions
        self.buffer_pos_dir = pos_dir  # 3D position directions
        self.buffer_dir = dir_2d  # 2D directions
        self.buffer_dir_3d = dir_vec  # 3D directions (world)
        self.buffer_normal_lum = normal
        self.buffer_weight = photon_weight
        # ch_mask is int32, convert to float for compatibility with conditioning
        self.buffer_ch_mask = ch_mask.float().unsqueeze(-1) if ch_mask.dim() == 1 else ch_mask.float()  # (N, 1)
        # Store primitive info if tracking
        if self.track_prim_info and prim_idx is not None:
            self.buffer_prim_idx = prim_idx
            self.buffer_shape_idx = shape_idx
        self.buffer_size = pos_2d_uv.shape[0]
        self.buffer_idx = 0
        self.total_generated += self.buffer_size
        if should_log:
            t_refill_end = time.time()
            print(
                f"{self.log_prefix} Refill {self.refill_count}: kept {self.buffer_size} samples "
                f"in {t_refill_end - t_refill_start:.3f}s"
            )
        
    def get_batch(self, batch_size: int):
        """
        Get a batch of samples from the buffer.
        Automatically refills when buffer is empty.
        
        Returns:
            dict with keys: 'ray_pos', 'ray_pos_lum', 'ray_pos_lum_world', 'ray_pos_uv',
            'ray_pos_dir', 'ray_dir', 'ray_dir_3d', 'ray_normal_lum', 'ch_mask'
            In thp_weighted mode, also includes 'photon_weight'.
            If track_prim_info is True, also includes 'prim_idx' and 'shape_idx'
        """
        # Refill if buffer is empty or depleted
        if self.buffer_pos is None or self.buffer_idx >= self.buffer_size:
            self.refill_buffer()
        
        # Extract batch
        start_idx = self.buffer_idx
        end_idx = min(start_idx + batch_size, self.buffer_size)
        
        batch = {
            'ray_pos': self.buffer_pos[start_idx:end_idx],  # 3D normalized positions
            'ray_pos_lum': self.buffer_pos_lum[start_idx:end_idx],  # 3D luminaire positions (-1 to 1)
            'ray_pos_lum_world': self.buffer_pos_lum_world[start_idx:end_idx],  # 3D luminaire positions (world)
            'ray_pos_uv': self.buffer_pos_uv[start_idx:end_idx],  # 2D UV positions
            'ray_pos_dir': self.buffer_pos_dir[start_idx:end_idx],  # 3D position directions
            'ray_dir': self.buffer_dir[start_idx:end_idx],  # 2D directions
            'ray_dir_3d': self.buffer_dir_3d[start_idx:end_idx],  # 3D directions
            'ray_normal_lum': self.buffer_normal_lum[start_idx:end_idx],  # Surface normal at luminaire hit
            'ch_mask': self.buffer_ch_mask[start_idx:end_idx],
        }
        if self.buffer_weight is not None:
            batch['photon_weight'] = self.buffer_weight[start_idx:end_idx]  # Scalar photon power/weight
        
        # Include primitive info if tracking
        if self.track_prim_info and self.buffer_prim_idx is not None:
            batch['prim_idx'] = self.buffer_prim_idx[start_idx:end_idx]
            batch['shape_idx'] = self.buffer_shape_idx[start_idx:end_idx]
        
        self.buffer_idx = end_idx
        
        return batch
    
    def _update_L_stats(self, L, ch_mask):
        """Update running statistics for L (radiance)"""
        # ch_mask is already int32 from trace_nonzero_miss_rays_torch
        if ch_mask.dtype == torch.int32:
            ch_mask_int = ch_mask
        else:
            ch_mask_int = ch_mask.int()
        
        for c in range(3):
            mask_c = (ch_mask_int == c)
            if mask_c.any():
                self.L_running_mean[c] = (self.L_running_mean[c] * self.L_running_count[c] + L[mask_c].sum()) / (self.L_running_count[c] + mask_c.sum())
                self.L_running_count[c] += mask_c.sum()
    
    def get_L_int(self):
        """Get current estimate of integrated radiance"""
        return self.L_running_mean.float()
