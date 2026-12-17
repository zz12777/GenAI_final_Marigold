"""Convert Metashape depth TIFFs to <kind>/<scene>/<name>.npy (meters, 1512 x 1008).

Reads straight from the zip so the 20 GB archive never has to be unpacked.
Non-positive / non-finite pixels = hole (NaN). Downsampled with the same
4 x 4 valid-median as the laser depth.

Usage:
  python convert_metashape.py --zip gai_output.zip --scene pipes \
      --member-dir gai_output/pipes/mesh_depth_maps/realscaledepth --out final_data
  (--start/--count process a slice, for short time limits)
"""
import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from common import ETH3D_H, ETH3D_W, WORK_H, WORK_W, block_median  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="zip file; omit to read --member-dir as a plain folder")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--member-dir", required=True, help="folder inside the zip holding *_mesh_depth_m.tif")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10_000)
    ap.add_argument("--kind", default="metashape", choices=["metashape", "mesh"],
                    help="metashape = MVS depth maps (main experiment); mesh = mesh-rendered depth (baseline)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply values by this to get meters (1 if the TIFFs are already in meters)")
    a = ap.parse_args()

    if a.zip:
        z = zipfile.ZipFile(a.zip)
        prefix = a.member_dir.rstrip("/") + "/"
        members = sorted(n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith((".tif", ".tiff")))
        read = lambda m: tifffile.imread(io.BytesIO(z.read(m)))  # noqa: E731
    else:  # plain folder
        members = sorted(str(p) for p in Path(a.member_dir).glob("*.tif*"))
        read = tifffile.imread
    out = Path(a.out) / a.kind / a.scene
    out.mkdir(parents=True, exist_ok=True)
    for m in members[a.start:a.start + a.count]:
        name = re.match(r"(DSC_\d+)", Path(m).name).group(1)
        try:
            d = np.squeeze(read(m)).astype(np.float32) * a.scale
        except Exception as e:  # noqa: BLE001  (e.g. a corrupted zip entry)
            print(f"{a.scene}/{name}: SKIPPED, cannot read ({e})", flush=True)
            continue
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        # depth maps may be stored at 1/1, 1/2, 1/4 ... of 6048 x 4032
        h, w = d.shape
        if abs(w / h - ETH3D_W / ETH3D_H) > 0.01 or w % WORK_W:
            raise ValueError(f"{m}: unexpected size {w}x{h}")
        s = block_median(d, w // WORK_W) if w > WORK_W else d
        assert s.shape == (WORK_H, WORK_W), s.shape
        np.save(out / f"{name}.npy", s)
        print(f"{a.scene}/{name}: {w}x{h}, hole {np.isnan(s).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
