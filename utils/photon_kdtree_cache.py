from __future__ import annotations

import concurrent.futures
import os
import pickle
import importlib
import re
import time
from typing import Callable, Iterable

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError as exc:
    raise RuntimeError("scipy is required for cKDTree. Install scipy to run this script.") from exc

KDTREE_DIRNAME = "photon_kdtrees"
_KDTREE_EPOCH_RE = re.compile(r"photon_kdtree_epoch(\d+)\.pkl$")
_PHOTON_MAP_EPOCH_RE = re.compile(r"photon_map_epoch(\d+)\.npz$")


def _resolve_pickle_module(module: str) -> str:
    try:
        importlib.import_module(module)
        return module
    except ModuleNotFoundError:
        pass

    if module.startswith("numpy._core."):
        alt = "numpy.core." + module[len("numpy._core."):]
        try:
            importlib.import_module(alt)
            return alt
        except ModuleNotFoundError:
            return module

    if module.startswith("numpy.core."):
        alt = "numpy._core." + module[len("numpy.core."):]
        try:
            importlib.import_module(alt)
            return alt
        except ModuleNotFoundError:
            return module

    return module


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module = _resolve_pickle_module(module)
        return super().find_class(module, name)


def parse_epoch_from_path(path: str | None) -> int | None:
    if not path:
        return None
    base = os.path.basename(path)
    match = _PHOTON_MAP_EPOCH_RE.search(base)
    if match:
        return int(match.group(1))
    match = _KDTREE_EPOCH_RE.search(base)
    if match:
        return int(match.group(1))
    return None


def default_kdtree_dir(photon_map_path: str | None, photon_map_dir: str | None) -> str:
    if photon_map_dir:
        maps_dir = os.path.abspath(photon_map_dir)
    elif photon_map_path:
        maps_dir = os.path.dirname(os.path.abspath(photon_map_path))
    else:
        raise ValueError("photon_map_path or photon_map_dir required to infer kdtree dir.")
    if os.path.basename(maps_dir) == "photon_maps":
        experiment_dir = os.path.dirname(maps_dir)
    else:
        experiment_dir = os.path.dirname(maps_dir)
    return os.path.join(experiment_dir, KDTREE_DIRNAME)


def resolve_kdtree_path(
    kdtree_dir: str,
    *,
    epoch: int | None = None,
    photon_map_path: str | None = None,
) -> str:
    if os.path.isfile(kdtree_dir):
        return kdtree_dir
    if not os.path.isdir(kdtree_dir):
        raise FileNotFoundError(f"KDTree directory not found: {kdtree_dir}")

    if epoch is None:
        epoch = parse_epoch_from_path(photon_map_path)

    if epoch is not None:
        candidate = os.path.join(kdtree_dir, f"photon_kdtree_epoch{int(epoch):05d}.pkl")
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(f"KDTree not found for epoch {epoch} in {kdtree_dir}")

    candidates = []
    for name in os.listdir(kdtree_dir):
        match = _KDTREE_EPOCH_RE.search(name)
        if match:
            candidates.append((int(match.group(1)), os.path.join(kdtree_dir, name)))
    if not candidates:
        raise FileNotFoundError(f"No photon_kdtree_epoch*.pkl files found in {kdtree_dir}")
    candidates.sort()
    return candidates[-1][1]


def _build_kdtree_channel(
    idx: int,
    positions: np.ndarray,
    *,
    leafsize: int,
    balanced_tree: bool,
    compact_nodes: bool,
) -> tuple[int, cKDTree | None, int, float]:
    if positions.shape[0] == 0:
        return idx, None, 0, 0.0
    start = time.time()
    pos = np.ascontiguousarray(positions, dtype=np.float32)
    tree = cKDTree(pos, leafsize=leafsize, balanced_tree=balanced_tree, compact_nodes=compact_nodes)
    elapsed = time.time() - start
    return idx, tree, int(pos.shape[0]), elapsed


def build_kdtrees(
    positions_by_ch: Iterable[np.ndarray],
    *,
    leafsize: int = 16,
    balanced_tree: bool = True,
    compact_nodes: bool = True,
    parallel: bool = True,
    log: Callable[[str], None] | None = None,
) -> tuple[list[cKDTree | None], list[int], list[float]]:
    channel_names = ("R", "G", "B")
    positions_list = [np.asarray(pos) for pos in positions_by_ch]
    trees: list[cKDTree | None] = [None, None, None]
    totals = [0, 0, 0]
    times = [0.0, 0.0, 0.0]

    active = [idx for idx, pos in enumerate(positions_list) if pos.shape[0] > 0]
    if log:
        log("[KDTree] Building trees...")
    start_all = time.time()

    if parallel and len(active) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(active)) as executor:
            futures = [
                executor.submit(
                    _build_kdtree_channel,
                    idx,
                    positions_list[idx],
                    leafsize=leafsize,
                    balanced_tree=balanced_tree,
                    compact_nodes=compact_nodes,
                )
                for idx in active
            ]
            for future in concurrent.futures.as_completed(futures):
                idx, tree, count, elapsed = future.result()
                trees[idx] = tree
                totals[idx] = count
                times[idx] = elapsed
    else:
        for idx in range(3):
            idx, tree, count, elapsed = _build_kdtree_channel(
                idx,
                positions_list[idx],
                leafsize=leafsize,
                balanced_tree=balanced_tree,
                compact_nodes=compact_nodes,
            )
            trees[idx] = tree
            totals[idx] = count
            times[idx] = elapsed

    if log:
        for idx, elapsed in enumerate(times):
            if totals[idx] > 0:
                log(
                    f"[KDTree] Channel {channel_names[idx]}: {totals[idx]} points "
                    f"in {elapsed:.2f}s"
                )
        log(f"[KDTree] Total build time: {time.time() - start_all:.2f}s")

    return trees, totals, times


def save_kdtrees(
    output_dir: str,
    epoch: int,
    trees: list[cKDTree | None],
    totals: list[int],
    *,
    leafsize: int,
    balanced_tree: bool,
    compact_nodes: bool,
    photon_map_path: str | None = None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"photon_kdtree_epoch{int(epoch):05d}.pkl")
    payload = {
        "epoch": int(epoch),
        "trees": trees,
        "totals": [int(total) for total in totals],
        "leafsize": int(leafsize),
        "balanced_tree": bool(balanced_tree),
        "compact_nodes": bool(compact_nodes),
        "photon_map_path": photon_map_path,
    }
    with open(out_path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def load_kdtrees(path: str) -> tuple[list[cKDTree | None], dict]:
    with open(path, "rb") as handle:
        try:
            payload = pickle.load(handle)
        except ModuleNotFoundError:
            handle.seek(0)
            payload = _CompatUnpickler(handle).load()
    trees = payload.get("trees")
    if trees is None:
        raise ValueError(f"KDTree payload missing trees: {path}")
    return trees, payload
