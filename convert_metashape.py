"""Convert Metashape depth TIFFs (meters, 6048 x 4032) to metashape/<scene>/<name>.npy.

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

from common import ETH3D_H, ETH3D_W, WORK_H, WORK_W, block_median


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--member-dir", required=True, help="folder inside the zip holding *_mesh_depth_m.tif")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10_000)
    a = ap.parse_args()

    z = zipfile.ZipFile(a.zip)
    prefix = a.member_dir.rstrip("/") + "/"
    members = sorted(n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(".tif"))
    out = Path(a.out) / "metashape" / a.scene
    out.mkdir(parents=True, exist_ok=True)
    for m in members[a.start:a.start + a.count]:
        name = re.match(r"(DSC_\d+)", Path(m).name).group(1)
        d = tifffile.imread(io.BytesIO(z.read(m))).astype(np.float32)
        if d.shape != (ETH3D_H, ETH3D_W):
            raise ValueError(f"{m}: shape {d.shape}")
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        s = block_median(d, ETH3D_W // WORK_W)
        assert s.shape == (WORK_H, WORK_W)
        np.save(out / f"{name}.npy", s)
        print(f"{a.scene}/{name}: hole {np.isnan(s).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
