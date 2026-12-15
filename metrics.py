"""Depth metrics, computed only on the pixels in `mask`."""
import numpy as np


def depth_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    m = mask & np.isfinite(pred) & np.isfinite(gt) & (gt > 0)
    n = int(m.sum())
    if n == 0:
        return {"n_pixels": 0, "abs_rel": np.nan, "delta1": np.nan, "rmse": np.nan}
    p = np.clip(pred[m].astype(np.float64), 1e-6, None)
    g = gt[m].astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    return {
        "n_pixels": n,
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "delta1": float(np.mean(ratio < 1.25)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
    }
