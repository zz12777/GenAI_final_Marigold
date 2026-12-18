"""Steps 2-6: sanity check, alignment, filling, metrics, summary tables.

Usage:  python run_eval.py --root final_data --out results

Writes
  results/sanity.csv              step 1: Marigold aligned directly to laser (paper protocol)
  results/per_image.csv           every image x method x alignment
  results/summary_method.csv      E1 / E2 / E3: mean over images
  results/summary_scene.csv       per scene
  results/summary_holebin.csv     E4: by hole ratio bin
  results/timing_summary.csv      mean ms per method/setting (from timing.csv)
"""
import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

import align as align_mod
from common import eval_mask, hole_ratio, is_disparity, list_methods, list_names, list_scenes, load_npy
from interp_baseline import fill_linear, fill_nearest
from metrics import depth_metrics

HOLE_BINS = [0, 0.40, 0.70, 1.01]  # MVS holes are large: most images >30%
HOLE_LABELS = ["<40%", "40-70%", ">70%"]


def aligners():
    """Every align_* function in align.py (global now; local ones once added)."""
    return {name[len("align_"):]: fn for name, fn in inspect.getmembers(align_mod, inspect.isfunction)
            if name.startswith("align_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="final_data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-linear", action="store_true", help="skip the slower linear interpolation")
    ap.add_argument("--scenes", nargs="*", help="only these scenes (results then go to per_image_<scenes>.csv)")
    ap.add_argument("--part", default="0/1", help="i/n: only every n-th image starting at i (to split long runs)")
    ap.add_argument("--merge", action="store_true", help="only rebuild summaries from all per_image_*.csv in --out")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    methods, al = list_methods(root), aligners()
    print(f"methods: {methods}\nalignments: {list(al)}")
    rows, sanity = [], []

    if args.merge:
        df = pd.concat([pd.read_csv(p) for p in sorted(out.glob("per_image_*.csv"))], ignore_index=True)
        summarize(df, out, root)
        return
    scenes = args.scenes or list_scenes(root)
    part_i, part_n = map(int, args.part.split("/"))
    tag = "_".join(scenes) + (f"_part{part_i}of{part_n}" if part_n > 1 else "")
    for scene in scenes:
        for name in list_names(root, scene)[part_i::part_n]:
            laser = load_npy(root / "laser" / scene / f"{name}.npy")
            ms_path = root / "metashape" / scene / f"{name}.npy"
            if not ms_path.exists():
                print(f"skip {scene}/{name}: no Metashape depth")
                continue
            meta = load_npy(ms_path)
            mask = eval_mask(meta, laser)
            base = {"scene": scene, "name": name, "hole_ratio": hole_ratio(meta),
                    "eval_ratio": float(mask.mean())}

            # classical baselines
            fills = {"interp_nearest": fill_nearest(meta)}
            if not args.no_linear:
                fills["interp_linear"] = fill_linear(meta)
            mesh_path = root / "mesh" / scene / f"{name}.npy"
            if mesh_path.exists():
                # Metashape's own hole filling: the mesh surface rendered into the camera.
                # Where the mesh has no surface either, fall back to nearest so every
                # method is scored on the same pixels.
                mesh = load_npy(mesh_path)
                filled = np.where(np.isfinite(meta), meta, mesh)
                base["mesh_cover"] = float(np.isfinite(mesh[mask]).mean()) if mask.any() else np.nan
                fills["mesh"] = fill_nearest(filled)
            for m, filled in fills.items():
                rows.append({**base, "method": m, "align": "-", **depth_metrics(filled, laser, mask)})

            for m in methods:
                p = root / "pred" / m / scene / f"{name}.npy"
                if not p.exists():
                    continue
                rel, disp = load_npy(p), is_disparity(m)

                # step 1 sanity check: align straight to laser, score on all laser pixels
                if m.startswith("marigold"):
                    to_laser = align_mod.align_global(rel, laser, disparity=disp)
                    sanity.append({"scene": scene, "name": name, "method": m,
                                   **depth_metrics(to_laser, laser, np.isfinite(laser))})

                # main experiment: align to Metashape only, fill, score in holes
                for a_name, fn in al.items():
                    try:
                        aligned = fn(rel, meta, disparity=disp)
                    except ValueError as e:
                        print(f"{scene}/{name} {m} {a_name}: {e}")
                        continue
                    filled = align_mod.fill_holes(meta, aligned)
                    rows.append({**base, "method": m, "align": a_name,
                                 **depth_metrics(filled, laser, mask)})
            print(f"{scene}/{name}: hole {base['hole_ratio']:.1%}, scored {base['eval_ratio']:.1%}")

    df = pd.DataFrame(rows)
    if sanity:
        pd.DataFrame(sanity).to_csv(out / (f"sanity_{tag}.csv" if args.scenes else "sanity.csv"),
                                    index=False)
    if args.scenes:
        df.to_csv(out / f"per_image_{tag}.csv", index=False)
        print(f"wrote per_image_{tag}.csv; run with --merge after all scenes")
        return
    summarize(df, out, root)


def summarize(df, out, root):
    df["hole_bin"] = pd.cut(df["hole_ratio"], HOLE_BINS, labels=HOLE_LABELS, right=False)
    df.to_csv(out / "per_image.csv", index=False)
    cols = ["abs_rel", "delta1", "rmse"]
    keys = ["method", "align"]
    df.groupby(keys)[cols].mean().round(4).to_csv(out / "summary_method.csv")
    df.groupby(["scene"] + keys)[cols].mean().round(4).to_csv(out / "summary_scene.csv")
    df.groupby(["hole_bin"] + keys, observed=True)[cols].agg(["mean", "count"]).round(4).to_csv(
        out / "summary_holebin.csv")
    sp = sorted(out.glob("sanity_*.csv"))
    if sp or (out / "sanity.csv").exists():
        s = pd.concat([pd.read_csv(p) for p in sp]) if sp else pd.read_csv(out / "sanity.csv")
        s.to_csv(out / "sanity.csv", index=False)
        print("\nsanity check (Marigold aligned to laser):")
        print(s.groupby("method")[cols].mean().round(4))

    if (root / "timing.csv").exists():
        t = pd.read_csv(root / "timing.csv")
        t.groupby(["method", "setting", "gpu"])["ms"].agg(["mean", "std", "count"]).round(1).to_csv(
            out / "timing_summary.csv")

    print("\nmain results (mean over images, scored only in Metashape holes):")
    print(df.groupby(keys)[cols].mean().round(4))


if __name__ == "__main__":
    main()
