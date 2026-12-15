"""Convert ETH3D laser depth to the agreed .npy format.

ETH3D's  <scene>/ground_truth_depth/dslr_images/DSC_xxxx.JPG  are NOT images:
they are raw float32 depth (6048 x 4032, meters, inf = no value) matching the
ORIGINAL (distorted) DSLR photos, not the undistorted ones.

Usage:
    python prepare_laser.py --eth3d D:/.../data --out final_data --scenes pipes kicker delivery_area
Also writes images/<scene>/<name>.jpg (resized originals) when --images is given
(the folder holding <scene>/images/dslr_images/*.JPG from *_dslr_jpg.7z).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import ETH3D_W, WORK_W, WORK_H, block_median, load_eth3d_depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eth3d", required=True, help="folder that contains <scene>/ground_truth_depth")
    ap.add_argument("--out", required=True, help="final_data folder")
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--images", action="store_true", help="also export resized original photos")
    args = ap.parse_args()

    k = ETH3D_W // WORK_W  # 4
    src, out = Path(args.eth3d), Path(args.out)
    for scene in args.scenes:
        files = sorted((src / scene / "ground_truth_depth" / "dslr_images").glob("*.JPG"))
        (out / "laser" / scene).mkdir(parents=True, exist_ok=True)
        for f in files:
            d = block_median(load_eth3d_depth(f), k)
            assert d.shape == (WORK_H, WORK_W), d.shape
            np.save(out / "laser" / scene / f"{f.stem}.npy", d)
            line = f"{scene}/{f.stem}: valid {np.isfinite(d).mean():.1%}"
            if args.images:
                img = src / scene / "images" / "dslr_images" / f.name
                (out / "images" / scene).mkdir(parents=True, exist_ok=True)
                Image.open(img).convert("RGB").resize((WORK_W, WORK_H), Image.BICUBIC).save(
                    out / "images" / scene / f"{f.stem}.jpg", quality=95)
            print(line)


if __name__ == "__main__":
    main()
