"""Step 1: check that everyone's files line up before evaluating.

Usage:  python check_deliverables.py --root final_data
Exit code 1 if anything is wrong; every problem is printed.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from common import WORK_H, WORK_W, is_disparity, list_methods, list_scenes


def check_file(path: Path, kind: str, problems: list):
    try:
        a = np.load(path)
    except Exception as e:  # noqa: BLE001
        problems.append(f"{path}: cannot load ({e})")
        return
    if a.shape != (WORK_H, WORK_W):
        problems.append(f"{path}: shape {a.shape}, expected {(WORK_H, WORK_W)}")
    if a.dtype != np.float32:
        problems.append(f"{path}: dtype {a.dtype}, expected float32")
    fin = np.isfinite(a)
    if np.isinf(a).any():
        problems.append(f"{path}: contains inf (use NaN for no value)")
    if kind in ("laser", "metashape"):
        if (a[fin] <= 0).any():
            n = int((a[fin] <= 0).sum())
            problems.append(f"{path}: {n} pixels <= 0 (no-value must be NaN, not 0)")
        if fin.any():
            lo, hi = np.percentile(a[fin], [1, 99])
            if not (0.1 < lo and hi < 500):
                problems.append(f"{path}: depth range {lo:.2f}-{hi:.2f} m looks wrong (not meters?)")
    if kind == "pred" and not fin.all():
        problems.append(f"{path}: prediction has {(~fin).sum()} non-finite pixels")
    return fin.mean() if fin.size else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="final_data")
    root = Path(ap.parse_args().root)
    problems = []

    scenes = list_scenes(root)
    if not scenes:
        sys.exit(f"no scenes under {root / 'laser'}")
    methods = list_methods(root)
    print(f"scenes: {scenes}\nmethods: {methods}")

    for scene in scenes:
        names = {p.stem for p in (root / "laser" / scene).glob("*.npy")}
        groups = {"metashape": root / "metashape" / scene}
        groups.update({m: root / "pred" / m / scene for m in methods})
        for label, folder in groups.items():
            have = {p.stem for p in folder.glob("*.npy")}
            for n in sorted(names - have):
                problems.append(f"{label}/{scene}: missing {n}.npy")
            for n in sorted(have - names):
                problems.append(f"{label}/{scene}: extra {n}.npy (no laser file)")
        holes = []
        for n in sorted(names):
            check_file(root / "laser" / scene / f"{n}.npy", "laser", problems)
            p = root / "metashape" / scene / f"{n}.npy"
            if p.exists():
                v = check_file(p, "metashape", problems)
                if v is not None:
                    holes.append(1 - v)
            for m in methods:
                p = root / "pred" / m / scene / f"{n}.npy"
                if p.exists():
                    check_file(p, "pred", problems)
        if holes:
            print(f"{scene}: {len(names)} images, Metashape hole ratio "
                  f"mean {np.mean(holes):.1%} (min {np.min(holes):.1%}, max {np.max(holes):.1%})")

    if (root / "timing.csv").exists():
        import pandas as pd

        t = pd.read_csv(root / "timing.csv")
        need = {"scene", "name", "method", "setting", "ms", "gpu"}
        if not need <= set(t.columns):
            problems.append(f"timing.csv: columns {list(t.columns)}, need {sorted(need)}")
    else:
        problems.append("timing.csv: missing")

    print(f"disparity methods (aligned to 1/depth): {[m for m in methods if is_disparity(m)]}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nall good")


if __name__ == "__main__":
    main()
