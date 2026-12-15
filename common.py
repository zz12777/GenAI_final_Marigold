"""Shared helpers: paths, loading, resizing and the evaluation mask.

Folder layout (see README):
    final_data/
      images/<scene>/<name>.jpg
      laser/<scene>/<name>.npy        laser GT depth, meters, NaN = no value
      metashape/<scene>/<name>.npy    Metashape MVS depth, meters, NaN = hole
      pred/<method>/<scene>/<name>.npy  raw model output (no alignment)
      timing.csv
"""
from pathlib import Path

import numpy as np

# ETH3D DSLR originals (distorted) are 6048 x 4032; the laser depth maps match them.
ETH3D_W, ETH3D_H = 6048, 4032
# Working resolution agreed for all .npy files: 1/4 of the original.
WORK_W, WORK_H = 1512, 1008

# Methods whose raw output is (relative) disparity rather than depth.
DISPARITY_METHODS = {"dpt", "midas"}


def is_disparity(method: str) -> bool:
    return method.split("_")[0].lower() in DISPARITY_METHODS


def load_eth3d_depth(path) -> np.ndarray:
    """Read an ETH3D ground_truth_depth file (raw float32, row-major, inf = no value)."""
    d = np.fromfile(path, dtype=np.float32)
    if d.size != ETH3D_W * ETH3D_H:
        raise ValueError(f"{path}: {d.size} values, expected {ETH3D_W}x{ETH3D_H}")
    d = d.reshape(ETH3D_H, ETH3D_W)
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def block_median(depth: np.ndarray, k: int) -> np.ndarray:
    """Downsample by k with the median of the VALID values in each k x k block.

    The laser depth is a sparse point projection (~10% of pixels at full size),
    so nearest-neighbour resizing would throw most of it away. Blocks with no
    valid value stay NaN.
    """
    h, w = depth.shape
    h2, w2 = h // k, w // k
    blocks = depth[: h2 * k, : w2 * k].reshape(h2, k, w2, k).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(h2, w2, k * k)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.nanmedian(blocks, axis=2)
    return out.astype(np.float32)


def load_npy(path) -> np.ndarray:
    a = np.load(path).astype(np.float32)
    a[~np.isfinite(a)] = np.nan
    return a


def list_names(root: Path, scene: str):
    return sorted(p.stem for p in (root / "laser" / scene).glob("*.npy"))


def list_scenes(root: Path):
    return sorted(p.name for p in (root / "laser").iterdir() if p.is_dir())


def list_methods(root: Path):
    pred = root / "pred"
    if not pred.exists():
        return []
    return sorted(p.name for p in pred.iterdir() if p.is_dir())


def eval_mask(metashape: np.ndarray, laser: np.ndarray) -> np.ndarray:
    """Pixels we score: Metashape has a hole, laser has a value."""
    return np.isnan(metashape) & np.isfinite(laser)


def hole_ratio(metashape: np.ndarray) -> float:
    return float(np.isnan(metashape).mean())
