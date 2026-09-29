from __future__ import annotations

import math
from typing import Optional

import numpy as np


def _normalize_estimator_mode(estimator_mode: str) -> str:
    mode = str(estimator_mode).strip().lower()
    if mode in {"fixed", "radius"}:
        mode = "fixed_radius"
    return mode


def _ret(out: np.ndarray, stats: dict, *, return_stats: bool):
    if return_stats:
        return out, stats
    return out


def estimate_px_batch(
    positions: np.ndarray,
    normals: np.ndarray,
    tree,
    photon_dirs: np.ndarray,
    total_photons: int,
    knn_k: int,
    search_k: int,
    use_hemisphere: bool,
    hemisphere_mask: Optional[np.ndarray],
    *,
    estimator_mode: str = "knn",
    fixed_radius: Optional[float] = None,
    allow_k_eff: bool = True,
    workers: int = -1,
    return_stats: bool = False,
    photon_weights: Optional[np.ndarray] = None,
    total_weight: Optional[float] = None,
):
    estimator_mode = _normalize_estimator_mode(estimator_mode)

    weights = None
    if photon_weights is not None:
        weights = np.asarray(photon_weights, dtype=np.float32).reshape(-1)
    normalization = float(total_weight) if total_weight is not None else (
        float(np.sum(weights, dtype=np.float64)) if weights is not None else float(total_photons)
    )

    if estimator_mode == "fixed_radius":
        if normalization <= 0.0:
            out = np.zeros((positions.shape[0],), dtype=np.float32)
            stats = {"k_eff_used": False, "k_eff_count": 0, "insufficient": 0}
            return _ret(out, stats, return_stats=return_stats)

        radius = float(fixed_radius) if fixed_radius is not None else 0.0
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("fixed_radius estimator requires photon_fixed_radius > 0.")

        if not use_hemisphere and weights is None:
            sums = tree.query_ball_point(
                positions,
                r=radius,
                workers=workers,
                return_length=True,
            ).astype(np.float32, copy=False)
        else:
            neighbors = tree.query_ball_point(positions, r=radius, workers=workers)
            sums = np.zeros((positions.shape[0],), dtype=np.float32)
            if use_hemisphere:
                apply_hemi = (
                    np.asarray(hemisphere_mask, dtype=bool)
                    if hemisphere_mask is not None
                    else np.ones((positions.shape[0],), dtype=bool)
                )
                for i, idx_list in enumerate(neighbors):
                    if not idx_list:
                        continue
                    if not apply_hemi[i]:
                        if weights is None:
                            sums[i] = float(len(idx_list))
                        else:
                            idx_arr = np.asarray(idx_list, dtype=np.int64)
                            sums[i] = float(np.sum(weights[idx_arr], dtype=np.float64))
                        continue
                    idx_arr = np.asarray(idx_list, dtype=np.int64)
                    dirs = photon_dirs[idx_arr]
                    dot = np.sum(dirs * normals[i], axis=-1)
                    keep = dot < 0.0
                    if weights is None:
                        sums[i] = float(np.count_nonzero(keep))
                    else:
                        sums[i] = float(np.sum(weights[idx_arr[keep]], dtype=np.float64))
            else:
                for i, idx_list in enumerate(neighbors):
                    if not idx_list:
                        continue
                    idx_arr = np.asarray(idx_list, dtype=np.int64)
                    sums[i] = float(np.sum(weights[idx_arr], dtype=np.float64))

        denom = normalization * math.pi * radius * radius
        out = sums.astype(np.float32) / float(denom)
        stats = {"k_eff_used": False, "k_eff_count": 0, "insufficient": 0}
        return _ret(out, stats, return_stats=return_stats)

    if estimator_mode != "knn":
        raise ValueError(f"Unsupported photon estimator mode '{estimator_mode}'. Use 'knn' or 'fixed_radius'.")

    if normalization <= 0.0:
        out = np.zeros((positions.shape[0],), dtype=np.float32)
        stats = {"k_eff_used": False, "k_eff_count": 0, "insufficient": int(positions.shape[0])}
        return _ret(out, stats, return_stats=return_stats)

    if search_k < knn_k:
        search_k = knn_k
    search_k = min(search_k, total_photons)
    dists, idxs = tree.query(positions, k=search_k, workers=workers)
    if search_k == 1:
        dists = dists.reshape(-1, 1)
        idxs = idxs.reshape(-1, 1)

    dist_work = np.array(dists, copy=True)
    dist_work[~np.isfinite(dist_work)] = np.inf
    if use_hemisphere:
        dirs = photon_dirs[idxs]
        dot = np.sum(dirs * normals[:, None, :], axis=-1)
        keep = dot < 0.0
        if hemisphere_mask is not None:
            keep = np.where(hemisphere_mask[:, None], keep, True)
        dist_work[~keep] = np.inf

    valid_counts = np.isfinite(dist_work).sum(axis=1)
    insufficient = valid_counts < knn_k
    out = np.zeros((positions.shape[0],), dtype=np.float32)

    # If there are fewer available neighbors than knn_k, skip the fixed-k branch and let k_eff handle it.
    if search_k >= knn_k:
        kth = np.partition(dist_work, knn_k - 1, axis=1)[:, knn_k - 1]
        valid = np.isfinite(kth) & (kth > 0.0)
        if np.any(valid):
            if weights is None:
                numer = np.full((int(np.count_nonzero(valid)),), float(knn_k), dtype=np.float32)
            else:
                select = np.argpartition(dist_work[valid], knn_k - 1, axis=1)[:, :knn_k]
                idx_valid = idxs[valid]
                numer = np.sum(
                    weights[idx_valid[np.arange(idx_valid.shape[0])[:, None], select]],
                    axis=1,
                    dtype=np.float64,
                ).astype(np.float32)
            denom = normalization * math.pi * kth[valid] * kth[valid]
            out[valid] = numer / denom

    k_eff_count = 0
    if allow_k_eff and np.any(insufficient):
        idx_ins = np.where(insufficient)[0]
        dist_ins = dist_work[idx_ins]
        k_eff = valid_counts[idx_ins]
        k_eff_count = int(np.sum(k_eff > 0))
        if k_eff_count > 0:
            r_eff = np.max(
                np.where(np.isfinite(dist_ins), dist_ins, -np.inf),
                axis=1,
            )
            use_mask = (k_eff > 0) & np.isfinite(r_eff) & (r_eff > 0.0)
            if np.any(use_mask):
                if weights is None:
                    numer = k_eff[use_mask].astype(np.float32)
                else:
                    idx_eff = idx_ins[use_mask]
                    valid_eff = np.isfinite(dist_work[idx_eff])
                    numer = np.sum(
                        np.where(valid_eff, weights[idxs[idx_eff]], 0.0),
                        axis=1,
                        dtype=np.float64,
                    ).astype(np.float32)
                denom = normalization * math.pi * r_eff[use_mask] * r_eff[use_mask]
                out[idx_ins[use_mask]] = numer / denom

    stats = {
        "k_eff_used": bool(k_eff_count > 0),
        "k_eff_count": k_eff_count,
        "insufficient": int(np.sum(insufficient)),
    }
    return _ret(out, stats, return_stats=return_stats)


def estimate_fixed_radius_auto_by_channel(
    trees: list,
    photon_positions: list[np.ndarray],
    *,
    target_neighbors: int = 100,
    sample_count: int = 8192,
    quantile: float = 0.5,
    use_hemisphere: bool = False,
    hemisphere_keep_prob: float = 0.5,
    min_radius: float = 1e-6,
    workers: int = -1,
    photon_weights: Optional[list[np.ndarray]] = None,
    weight_mode: str = "auto",
    weight_search_k: Optional[int] = None,
    tile_size: int = 512,
) -> list[float]:
    quantile = float(np.clip(float(quantile), 0.0, 1.0))
    target_neighbors = max(int(target_neighbors), 1)
    sample_count = max(int(sample_count), 1)
    min_radius = max(float(min_radius), 1e-12)
    p_keep = float(np.clip(float(hemisphere_keep_prob), 1e-6, 1.0))
    mode = str(weight_mode or "auto").strip().lower()
    if mode not in {"auto", "count", "weight_mass", "weight_ess"}:
        raise ValueError("weight_mode must be one of: auto, count, weight_mass, weight_ess")

    radii = [min_radius, min_radius, min_radius]
    for ch in range(3):
        tree = trees[ch] if ch < len(trees) else None
        pos = photon_positions[ch] if ch < len(photon_positions) else None
        if tree is None or pos is None or int(pos.shape[0]) <= 1:
            continue

        n = int(pos.shape[0])
        weights = None
        if photon_weights is not None and ch < len(photon_weights) and photon_weights[ch] is not None:
            weights = np.asarray(photon_weights[ch], dtype=np.float32).reshape(-1)
            if int(weights.shape[0]) != n:
                raise ValueError(
                    f"photon_weights[{ch}] length {weights.shape[0]} does not match positions length {n}."
                )
        channel_mode = mode
        if channel_mode == "auto":
            channel_mode = "weight_mass" if weights is not None else "count"
        if weights is None and channel_mode in {"weight_mass", "weight_ess"}:
            channel_mode = "count"

        m = min(sample_count, n)
        if m == n:
            query = pos
        else:
            idx = np.random.choice(n, size=m, replace=False)
            query = pos[idx]

        if channel_mode == "count":
            # +1 skips the self-distance when querying over the same point set.
            k_query = min(target_neighbors + 1, n)
            if k_query <= 1:
                continue
            dists, _ = tree.query(query, k=k_query, workers=workers)
            if k_query == 1:
                dists = dists.reshape(-1, 1)

            kth = dists[:, k_query - 1]
            valid = np.isfinite(kth) & (kth > 0.0)
            if np.any(valid):
                radius = float(np.quantile(kth[valid], quantile))
            else:
                finite_pos = dists[np.isfinite(dists) & (dists > 0.0)]
                if finite_pos.size == 0:
                    continue
                radius = float(np.quantile(finite_pos, quantile))
        else:
            total_weight = float(np.sum(weights, dtype=np.float64))
            if not np.isfinite(total_weight) or total_weight <= 0.0:
                continue
            k_query = int(weight_search_k) if weight_search_k is not None else int(target_neighbors * 8)
            k_query = min(max(k_query, target_neighbors + 1), n)
            tile = max(int(tile_size), 1)
            channel_radii = []
            target_mass = float(target_neighbors) * total_weight / float(n)
            for start in range(0, m, tile):
                end = min(m, start + tile)
                dists, idxs = tree.query(query[start:end], k=k_query, workers=workers)
                if k_query == 1:
                    dists = dists.reshape(-1, 1)
                    idxs = idxs.reshape(-1, 1)
                valid = np.isfinite(dists) & (dists > 0.0) & (idxs >= 0) & (idxs < n)
                safe_idxs = np.where(valid, idxs, 0)
                w = weights[safe_idxs].astype(np.float64, copy=False)
                w = np.where(valid & np.isfinite(w) & (w > 0.0), w, 0.0)
                cum_w = np.cumsum(w, axis=1)
                if channel_mode == "weight_mass":
                    reached = cum_w >= target_mass
                else:
                    cum_w2 = np.cumsum(w * w, axis=1)
                    ess = (cum_w * cum_w) / (cum_w2 + 1e-300)
                    reached = ess >= float(target_neighbors)
                any_reached = np.any(reached, axis=1)
                first = np.argmax(reached, axis=1)
                fallback = np.sum(valid, axis=1) - 1
                chosen = np.where(any_reached, first, fallback)
                rows = np.arange(end - start)
                good = chosen >= 0
                if np.any(good):
                    chosen_d = dists[rows[good], chosen[good]]
                    chosen_d = chosen_d[np.isfinite(chosen_d) & (chosen_d > 0.0)]
                    if chosen_d.size > 0:
                        channel_radii.append(chosen_d.astype(np.float64, copy=False))
            if not channel_radii:
                continue
            radius = float(np.quantile(np.concatenate(channel_radii, axis=0), quantile))

        if use_hemisphere:
            radius *= float(np.sqrt(1.0 / p_keep))
        radii[ch] = max(radius, min_radius)
    return radii


def _estimate_px_batch(
    positions: np.ndarray,
    normals: np.ndarray,
    tree,
    photon_dirs: np.ndarray,
    total_photons: int,
    knn_k: int,
    search_k: int,
    use_hemisphere: bool,
    hemisphere_mask: Optional[np.ndarray],
    *,
    estimator_mode: str = "knn",
    fixed_radius: Optional[float] = None,
    allow_k_eff: bool = True,
    workers: int = -1,
    return_stats: bool = False,
    photon_weights: Optional[np.ndarray] = None,
    total_weight: Optional[float] = None,
):
    return estimate_px_batch(
        positions=positions,
        normals=normals,
        tree=tree,
        photon_dirs=photon_dirs,
        total_photons=total_photons,
        knn_k=knn_k,
        search_k=search_k,
        use_hemisphere=use_hemisphere,
        hemisphere_mask=hemisphere_mask,
        estimator_mode=estimator_mode,
        fixed_radius=fixed_radius,
        allow_k_eff=allow_k_eff,
        workers=workers,
        return_stats=return_stats,
        photon_weights=photon_weights,
        total_weight=total_weight,
    )


def _estimate_fixed_radius_auto_by_channel(
    trees: list,
    photon_positions: list[np.ndarray],
    *,
    target_neighbors: int = 100,
    sample_count: int = 8192,
    quantile: float = 0.5,
    use_hemisphere: bool = False,
    hemisphere_keep_prob: float = 0.5,
    min_radius: float = 1e-6,
    workers: int = -1,
    photon_weights: Optional[list[np.ndarray]] = None,
    weight_mode: str = "auto",
    weight_search_k: Optional[int] = None,
    tile_size: int = 512,
) -> list[float]:
    return estimate_fixed_radius_auto_by_channel(
        trees=trees,
        photon_positions=photon_positions,
        target_neighbors=target_neighbors,
        sample_count=sample_count,
        quantile=quantile,
        use_hemisphere=use_hemisphere,
        hemisphere_keep_prob=hemisphere_keep_prob,
        min_radius=min_radius,
        workers=workers,
        photon_weights=photon_weights,
        weight_mode=weight_mode,
        weight_search_k=weight_search_k,
        tile_size=tile_size,
    )
