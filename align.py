"""Alignment and hole filling.

Global alignment (baseline): one scale s and shift t for the whole image,
    min_{s,t} sum_{i in Omega} (s * m_i + t - d_i)^2
where m is the model's relative output, d the target and Omega the pixels
where the target has a value.

Depth models (Marigold) are aligned to depth. Disparity models (DPT, MiDaS)
are aligned to 1/depth and then inverted back to depth.

Local alignment (李奕蓂): moving-window least squares. Every pixel gets its own
s, t fitted on the known pixels inside a (2r+1) x (2r+1) window; it falls back
to the global fit where the window has too few known pixels, too little
variance, or a non-positive slope.

Every align_* function has the signature align_xxx(rel, target_depth, disparity=False) -> depth
and is picked up automatically by run_eval.py.
"""
import numpy as np
from scipy.ndimage import uniform_filter


def fit_scale_shift(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """Weighted least squares for y ~ s*x + t."""
    if w is None:
        w = np.ones_like(x)
    A = np.stack([x * np.sqrt(w), np.sqrt(w)], axis=1)
    s, t = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
    return float(s), float(t)


def _to_depth(z: np.ndarray, y_valid: np.ndarray, disparity: bool) -> np.ndarray:
    """Non-positive affine extrapolations are non-physical: replace them by the
    smallest observed target (farthest depth / smallest disparity), as in 李奕蓂's code."""
    z = np.where(np.isfinite(z) & (z > 0), z, y_valid.min())
    return (1.0 / z if disparity else z).astype(np.float32)


def align_global(rel: np.ndarray, target_depth: np.ndarray, disparity: bool = False,
                 min_depth: float = 1e-3) -> np.ndarray:
    """Return a full depth map (meters) from a relative prediction.

    rel           raw model output (depth-like or disparity-like), H x W
    target_depth  depth in meters with NaN where unknown (e.g. Metashape)
    disparity     True for DPT / MiDaS
    """
    valid = np.isfinite(target_depth) & np.isfinite(rel) & (target_depth > 0)
    if valid.sum() < 10:
        raise ValueError("too few valid pixels to align")
    x = rel[valid].astype(np.float64)
    y = target_depth[valid].astype(np.float64)
    if disparity:
        y = 1.0 / y
    s, t = fit_scale_shift(x, y)
    return _to_depth(s * rel.astype(np.float64) + t, y, disparity)


def fill_holes(metashape: np.ndarray, aligned: np.ndarray) -> np.ndarray:
    """Keep Metashape where it has a value; use the aligned prediction in holes."""
    return np.where(np.isfinite(metashape), metashape, aligned).astype(np.float32)


def align_local(rel: np.ndarray, target_depth: np.ndarray, disparity: bool = False,
                radius: int = 96, min_count: int = 64, min_depth: float = 1e-3) -> np.ndarray:
    """Moving-window alignment (window 2*radius+1 = 193 px at 1512 x 1008), after 李奕蓂."""
    valid = np.isfinite(target_depth) & np.isfinite(rel) & (target_depth > 0)
    if valid.sum() < 10:
        raise ValueError("too few valid pixels to align")
    x = np.nan_to_num(rel.astype(np.float64))
    y = np.zeros_like(x)
    y[valid] = 1.0 / target_depth[valid] if disparity else target_depth[valid]
    s, t = fit_scale_shift(x[valid], y[valid])
    var_all = x[valid].var()
    width = 2 * radius + 1

    def box(a):
        return uniform_filter(a, size=width, mode="constant", output=np.float64)

    w = box(valid.astype(np.float64))
    denom = np.maximum(w, 1.0 / width ** 2)
    a = np.where(valid, x, 0.0)
    mx, my = box(a) / denom, box(y) / denom
    var = box(a * a) / denom - mx * mx
    cov = box(a * y) / denom - mx * my
    use = (w * width ** 2 >= min_count - 1e-6) & (var > max(1e-14, var_all * 1e-4)) & (cov > 0)
    slope = np.divide(cov, var, out=np.zeros_like(x), where=use)
    local = slope * (x - mx) + my
    out = np.where(use & np.isfinite(local), local, s * x + t)
    return _to_depth(out, y[valid], disparity)
