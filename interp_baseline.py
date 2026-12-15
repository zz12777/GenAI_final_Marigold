"""Classical baseline: fill Metashape holes by interpolation, no learning."""
import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata


def fill_nearest(depth: np.ndarray) -> np.ndarray:
    """Each hole pixel takes the value of the nearest valid pixel."""
    holes = ~np.isfinite(depth)
    if not holes.any():
        return depth.copy()
    _, (iy, ix) = ndimage.distance_transform_edt(holes, return_indices=True)
    return depth[iy, ix].astype(np.float32)


def fill_linear(depth: np.ndarray, max_points: int = 300_000, seed: int = 0) -> np.ndarray:
    """Linear (Delaunay) interpolation; outside the convex hull falls back to nearest."""
    valid = np.isfinite(depth)
    if valid.all():
        return depth.copy()
    ys, xs = np.nonzero(valid)
    if len(ys) > max_points:  # subsample to keep Delaunay fast
        idx = np.random.default_rng(seed).choice(len(ys), max_points, replace=False)
        ys, xs = ys[idx], xs[idx]
    hy, hx = np.nonzero(~valid)
    vals = griddata(np.stack([ys, xs], 1), depth[ys, xs], (hy, hx), method="linear")
    out = depth.copy()
    out[hy, hx] = vals
    near = fill_nearest(depth)
    out[~np.isfinite(out)] = near[~np.isfinite(out)]
    return out.astype(np.float32)
