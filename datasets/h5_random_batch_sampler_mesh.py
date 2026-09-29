import os
import glob
import numpy as np
import h5py


class H5RandomBatchSamplerMesh:
    """
    Sequential batch sampler for random-batch H5 datasets that include normals.

        Expected H5 layout:
            - datasets: hit_pos (N,3), ray_dir (N,3), normal (N,3), radiance (N,3), batch_offsets (B+1,)
            - optional dataset: weights (N,)
      - datasets: sphere_center (3,), sphere_radius (scalar)
      - attrs: batch_size, num_batches (optional; offsets are authoritative)
    """

    def __init__(
        self,
        h5_paths,
        *,
        value_key="radiance",
        metadata_rtol: float = 1e-5,
        metadata_atol: float = 1e-3,
    ):
        if isinstance(h5_paths, (str, bytes)):
            h5_paths = [h5_paths]
        self._paths = [str(p) for p in h5_paths]
        if not self._paths:
            raise ValueError("h5_paths must be a non-empty path or list of paths")
        self.value_key = str(value_key)
        self.metadata_rtol = float(metadata_rtol)
        self.metadata_atol = float(metadata_atol)

        self._files = []
        self._batch_offsets = []
        self._hit_pos_ds = []
        self._ray_dir_ds = []
        self._normal_ds = []
        self._value_ds = []
        self._weights_ds = []
        self._num_batches = []
        self._batch_size = None

        self.sphere_center = None
        self.sphere_radius = None
        self._sphere_bbox_min = None
        self._sphere_bbox_max = None
        self.bbox_min_lum = None
        self.bbox_max_lum = None
        self._bbox_lum_shards = 0

        self._file_idx = 0
        self._batch_idx = 0

        for path in self._paths:
            h5 = h5py.File(path, "r")
            try:
                if "batch_offsets" not in h5:
                    raise KeyError(f"Missing dataset 'batch_offsets' in {path}")
                required = ["hit_pos", "ray_dir", "normal", self.value_key]
                for key in required:
                    if key not in h5:
                        raise KeyError(f"Missing dataset '{key}' in {path}")
                if "sphere_center" not in h5 or "sphere_radius" not in h5:
                    raise KeyError(f"Missing sphere metadata (sphere_center/sphere_radius) in {path}")

                offsets = np.asarray(h5["batch_offsets"], dtype=np.int64)
                if offsets.ndim != 1 or offsets.size < 2:
                    raise ValueError(f"batch_offsets must be 1D with length >= 2 in {path}")
                if not np.all(offsets[1:] >= offsets[:-1]):
                    raise ValueError(f"batch_offsets must be non-decreasing in {path}")

                hit_pos_ds = h5["hit_pos"]
                ray_dir_ds = h5["ray_dir"]
                normal_ds = h5["normal"]
                value_ds = h5[self.value_key]
                weights_ds = h5["weights"] if "weights" in h5 else None
                for ds_name, ds in [
                    ("hit_pos", hit_pos_ds),
                    ("ray_dir", ray_dir_ds),
                    ("normal", normal_ds),
                    (self.value_key, value_ds),
                ]:
                    if ds.ndim != 2 or ds.shape[1] != 3:
                        raise ValueError(f"{ds_name} must have shape (N,3) in {path}")
                if weights_ds is not None:
                    if weights_ds.ndim != 1:
                        raise ValueError(f"weights must have shape (N,) in {path}")

                total_samples = int(hit_pos_ds.shape[0])
                if int(offsets[-1]) > total_samples:
                    raise ValueError(f"batch_offsets exceed dataset length in {path}")
                if int(offsets[-1]) != total_samples:
                    raise ValueError(
                        f"Expected batch_offsets[-1]==N ({total_samples}) but got {int(offsets[-1])} in {path}"
                    )
                sizes = np.diff(offsets)
                if np.any(sizes <= 0):
                    raise ValueError(f"Found empty/negative batch in batch_offsets for {path}")

                batch_size = int(sizes[0])
                if not np.all(sizes == batch_size):
                    raise ValueError(f"Expected constant batch size but found varying batch sizes in {path}")

                if self._batch_size is None:
                    self._batch_size = batch_size
                elif self._batch_size != batch_size:
                    raise ValueError(
                        f"Batch size mismatch across shards: {self._batch_size} vs {batch_size} in {path}"
                    )

                center = np.asarray(h5["sphere_center"], dtype=np.float32)
                radius = float(np.array(h5["sphere_radius"]))
                if center.shape != (3,):
                    raise ValueError(f"sphere_center must have shape (3,) in {path}")
                sphere_bbox_min = center - np.float32(radius)
                sphere_bbox_max = center + np.float32(radius)
                if self.sphere_center is None:
                    self.sphere_center = center.copy()
                    self.sphere_radius = radius
                    self._sphere_bbox_min = sphere_bbox_min.copy()
                    self._sphere_bbox_max = sphere_bbox_max.copy()
                else:
                    self._sphere_bbox_min = np.minimum(self._sphere_bbox_min, sphere_bbox_min)
                    self._sphere_bbox_max = np.maximum(self._sphere_bbox_max, sphere_bbox_max)

                has_bbox_min_lum = "bbox_min_lum" in h5
                has_bbox_max_lum = "bbox_max_lum" in h5
                if has_bbox_min_lum != has_bbox_max_lum:
                    raise ValueError(
                        f"Expected bbox_min_lum and bbox_max_lum to both be present or both be absent in {path}"
                    )

                if has_bbox_min_lum:
                    bbox_min_lum = np.asarray(h5["bbox_min_lum"], dtype=np.float32)
                    bbox_max_lum = np.asarray(h5["bbox_max_lum"], dtype=np.float32)
                    if bbox_min_lum.shape != (3,) or bbox_max_lum.shape != (3,):
                        raise ValueError(f"bbox_min_lum/bbox_max_lum must have shape (3,) in {path}")
                    if self.bbox_min_lum is None:
                        self.bbox_min_lum = bbox_min_lum.copy()
                        self.bbox_max_lum = bbox_max_lum.copy()
                    else:
                        self.bbox_min_lum = np.minimum(self.bbox_min_lum, bbox_min_lum)
                        self.bbox_max_lum = np.maximum(self.bbox_max_lum, bbox_max_lum)
                    self._bbox_lum_shards += 1

                self._files.append(h5)
                self._batch_offsets.append(offsets)
                self._hit_pos_ds.append(hit_pos_ds)
                self._ray_dir_ds.append(ray_dir_ds)
                self._normal_ds.append(normal_ds)
                self._value_ds.append(value_ds)
                self._weights_ds.append(weights_ds)
                self._num_batches.append(int(offsets.size - 1))
            except Exception:
                h5.close()
                raise

        if self._batch_size is None:
            raise ValueError("Failed to infer batch size from batch_offsets")

        self.batch_size = int(self._batch_size)
        self.num_shards = int(len(self._files))
        self.total_batches = int(sum(self._num_batches))
        self._batch_cumsum = np.concatenate(([0], np.cumsum(self._num_batches))).astype(np.int64)

        if self._sphere_bbox_min is not None and self._sphere_bbox_max is not None:
            self.sphere_center = 0.5 * (self._sphere_bbox_min + self._sphere_bbox_max)
            self.sphere_radius = float(np.max(self._sphere_bbox_max - self.sphere_center))

        if 0 < self._bbox_lum_shards < self.num_shards:
            raise ValueError(
                "bbox_min_lum/bbox_max_lum metadata is present for only a subset of shards "
                f"({self._bbox_lum_shards}/{self.num_shards})."
            )

        print(
            f"H5RandomBatchSamplerWithNormal ready with {self.num_shards} shard(s) "
            f"(batch_size={self.batch_size}, total_batches={self.total_batches})."
        )

    def close(self):
        for h5 in self._files:
            try:
                h5.close()
            except Exception:
                pass
        self._files = []
        self._batch_offsets = []
        self._hit_pos_ds = []
        self._ray_dir_ds = []
        self._normal_ds = []
        self._value_ds = []
        self._weights_ds = []

    def _fetch_batch(self, file_idx: int, batch_idx: int):
        offsets = self._batch_offsets[file_idx]
        start = int(offsets[batch_idx])
        end = int(offsets[batch_idx + 1])

        hit_pos = np.asarray(self._hit_pos_ds[file_idx][start:end], dtype=np.float32)
        ray_dir = np.asarray(self._ray_dir_ds[file_idx][start:end], dtype=np.float32)
        normal = np.asarray(self._normal_ds[file_idx][start:end], dtype=np.float32)
        values = np.asarray(self._value_ds[file_idx][start:end], dtype=np.float32)
        if self._weights_ds[file_idx] is not None:
            weights = np.asarray(self._weights_ds[file_idx][start:end], dtype=np.float32)
        else:
            weights = np.ones((values.shape[0],), dtype=np.float32)

        return hit_pos, ray_dir, normal, values, weights

    def _resolve_global_batch_index(self, global_batch_idx: int):
        idx = int(global_batch_idx)
        if idx < 0 or idx >= self.total_batches:
            raise IndexError(f"global_batch_idx out of range: {idx} (total_batches={self.total_batches})")
        file_idx = int(np.searchsorted(self._batch_cumsum, idx, side="right") - 1)
        batch_idx = int(idx - self._batch_cumsum[file_idx])
        return file_idx, batch_idx

    def get_batch_by_index(self, global_batch_idx: int):
        if not self._files:
            raise ValueError("Sampler is closed.")
        file_idx, batch_idx = self._resolve_global_batch_index(global_batch_idx)
        return self._fetch_batch(file_idx, batch_idx)

    def sample(self, batch_size):
        n_samples = int(batch_size)
        if n_samples != int(self.batch_size):
            raise ValueError(
                f"Random-batch datasets require batch_size=={self.batch_size} "
                f"(got {n_samples})."
            )
        if not self._files:
            raise ValueError("Sampler is closed.")

        file_idx = int(self._file_idx)
        batch_idx = int(self._batch_idx)
        hit_pos, ray_dir, normal, values, weights = self._fetch_batch(file_idx, batch_idx)

        self._batch_idx += 1
        if self._batch_idx >= self._num_batches[file_idx]:
            self._batch_idx = 0
            self._file_idx = (self._file_idx + 1) % len(self._files)

        return hit_pos, ray_dir, normal, values, weights

    def __del__(self):
        self.close()


def resolve_h5_paths(data_path) -> list[str]:
    if isinstance(data_path, (list, tuple)):
        out = []
        for item in data_path:
            out.extend(resolve_h5_paths(item))
        return out

    data_path = str(data_path)

    if "{rank}" in data_path or "{world_size}" in data_path:
        env_rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
        env_world = os.environ.get("WORLD_SIZE", "1")
        return [data_path.format(rank=int(env_rank), world_size=int(env_world))]

    if os.path.isdir(data_path):
        paths = sorted(glob.glob(os.path.join(data_path, "*.h5")))
        if not paths:
            raise FileNotFoundError(f"No .h5 files found under directory: {data_path}")
        return paths

    if any(ch in data_path for ch in ("*", "?", "[")):
        # Enable recursive patterns such as **/*.h5 for multi-level shard layouts.
        paths = sorted(glob.glob(data_path, recursive=True))
        if not paths:
            raise FileNotFoundError(f"No files matched glob: {data_path}")
        return paths

    if not os.path.exists(data_path) and data_path.lower().endswith(".h5"):
        base, ext = os.path.splitext(data_path)
        shard_paths = sorted(glob.glob(f"{base}_rank*{ext}"))
        if shard_paths:
            return shard_paths

    return [data_path]
