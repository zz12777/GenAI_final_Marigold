"""Build a small FAKE final_data/ to test the pipeline before real data arrives.

Not for the report. Depth = a tilted plane plus a few boxes; Metashape = depth
with blob-shaped holes; Marigold = affine copy of depth + noise; DPT/MiDaS =
affine copy of 1/depth + noise.

Usage:  python make_fake_data.py --out fake_data
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from common import WORK_H, WORK_W


def scene_depth(rng):
    yy, xx = np.mgrid[0:WORK_H, 0:WORK_W]
    d = 2.0 + 3.0 * yy / WORK_H + 0.5 * xx / WORK_W
    for _ in range(4):
        y0, x0 = rng.integers(0, WORK_H - 200), rng.integers(0, WORK_W - 300)
        d[y0:y0 + 200, x0:x0 + 300] = rng.uniform(1.2, 2.0)
    return d.astype(np.float32)


def blobs(rng, frac):
    noise = ndimage.gaussian_filter(rng.standard_normal((WORK_H, WORK_W)), 40)
    return noise > np.quantile(noise, 1 - frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fake_data")
    out = Path(ap.parse_args().out)
    rng = np.random.default_rng(0)
    timing = []
    for scene, n_img in [("fakeA", 3), ("fakeB", 2)]:
        for i in range(n_img):
            name = f"IMG_{i:04d}"
            d = scene_depth(rng)
            laser = d.copy()
            laser[blobs(rng, 0.25)] = np.nan          # laser misses some areas
            meta = d * rng.normal(1, 0.01, d.shape).astype(np.float32)
            meta[blobs(rng, [0.05, 0.2, 0.4][i % 3])] = np.nan  # Metashape holes
            mari = (d - d.min()) / (d.max() - d.min())
            mari = mari + rng.normal(0, 0.02, d.shape)
            disp = 1 / d
            preds = {"marigold": mari,
                     "dpt": 3.0 * disp + 0.1 + rng.normal(0, 0.03, d.shape),
                     "midas": 50 * disp + rng.normal(0, 1.0, d.shape)}
            for folder, arr in [("laser", laser), ("metashape", meta)] + \
                               [(f"pred/{m}", a) for m, a in preds.items()]:
                p = out / folder / scene
                p.mkdir(parents=True, exist_ok=True)
                np.save(p / f"{name}.npy", arr.astype(np.float32))
            (out / "images" / scene).mkdir(parents=True, exist_ok=True)
            g = (255 * (mari - mari.min()) / np.ptp(mari)).astype(np.uint8)
            Image.fromarray(np.stack([g] * 3, -1)).save(out / "images" / scene / f"{name}.jpg")
            for m, ms in [("marigold", 2100), ("dpt", 45), ("midas", 30)]:
                timing.append(f"{scene},{name},{m},default,{ms + rng.integers(-5, 5)},RTX 4060 Laptop")
    (out / "timing.csv").write_text("scene,name,method,setting,ms,gpu\n" + "\n".join(timing) + "\n")
    print("fake data written to", out)


if __name__ == "__main__":
    main()
