"""Alignment and hole filling.

Global alignment (baseline): one scale s and shift t for the whole image,
    min_{s,t} sum_{i in Omega} (s * m_i + t - d_i)^2
where m is the model's relative output, d the target and Omega the pixels
where the target has a value.

Depth models (Marigold) are aligned to depth. Disparity models (DPT, MiDaS)
are aligned to 1/depth and then inverted back to depth.

TODO (李奕蓂): local alignment (block-wise / neighbourhood-weighted).
Keep the same signature: align_xxx(rel, target_depth, disparity=False) -> depth.
"""
import numpy as np


def fit_scale_shift(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """Weighted least squares for y ~ s*x + t."""
    if w is None:
        w = np.ones_like(x)
    A = np.stack([x * np.sqrt(w), np.sqrt(w)], axis=1)
    s, t = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
    return float(s), float(t)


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
    out = s * rel.astype(np.float64) + t
    if disparity:
        out = 1.0 / np.clip(out, 1.0 / 1e4, None)  # disparity -> depth, cap at 10 km
    return np.clip(out, min_depth, None).astype(np.float32)


def fill_holes(metashape: np.ndarray, aligned: np.ndarray) -> np.ndarray:
    """Keep Metashape where it has a value; use the aligned prediction in holes."""
    return np.where(np.isfinite(metashape), metashape, aligned).astype(np.float32)
