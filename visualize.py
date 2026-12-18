"""Figures for the report.

  python visualize.py panel --root final_data --scene pipes --name DSC_0634 --out results
      E5: photo | Metashape (holes) | each method filled | laser, one shared colour scale
  python visualize.py bars --out results
      E4: AbsRel by hole-ratio bin, from results/per_image.csv
  python visualize.py table --out results
      E1 / E2: summary_method.csv as a Markdown table to paste into the report
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import align as align_mod  # noqa: E402
from common import is_disparity, list_methods, load_npy  # noqa: E402

CMAP = "Spectral_r"
NICE = {"interp_nearest": "Nearest", "interp_linear": "Linear", "mesh": "Metashape mesh",
        "marigold": "Marigold", "dpt": "DPT", "midas": "MiDaS"}


def nice(m, align=None):
    base = NICE.get(m, m)
    return base if align in (None, "-") else f"{base} ({align})"


def panel(root: Path, scene: str, name: str, out: Path, methods=None, align: str = "local"):
    laser = load_npy(root / "laser" / scene / f"{name}.npy")
    meta = load_npy(root / "metashape" / scene / f"{name}.npy")
    methods = methods or list_methods(root)
    filled = {}
    for m in methods:
        p = root / "pred" / m / scene / f"{name}.npy"
        if p.exists():
            fn = getattr(align_mod, f"align_{align}")
            a = fn(load_npy(p), meta, disparity=is_disparity(m))
            filled[m] = align_mod.fill_holes(meta, a)

    vals = np.concatenate([laser[np.isfinite(laser)], meta[np.isfinite(meta)]])
    vmin, vmax = np.percentile(vals, [2, 98])
    tiles = []
    img = root / "images" / scene / f"{name}.jpg"
    if img.exists():
        tiles.append(("Photo", plt.imread(img), None))
    tiles.append(("Metashape MVS (black = hole)", meta, CMAP))
    mesh_p = root / "mesh" / scene / f"{name}.npy"
    if mesh_p.exists():
        mesh = load_npy(mesh_p)
        tiles.append(("Metashape mesh", np.where(np.isfinite(meta), meta, mesh), CMAP))
    tiles += [(nice(m, align), d, CMAP) for m, d in filled.items()]
    tiles.append(("Laser ground truth", laser, CMAP))

    cols = min(4, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, data, cmap) in zip(axes.flat, tiles):
        if cmap is None:
            ax.imshow(data)
        else:
            shown = np.ma.masked_invalid(data)
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad("black")
            im = ax.imshow(shown, cmap=cm, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="depth (m)")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"E5_{scene}_{name}_{align}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("saved", path)


def bars(out: Path):
    df = pd.read_csv(out / "per_image.csv")
    df["align"] = df["align"].fillna("-")
    df["label"] = [nice(m, a) for m, a in zip(df["method"], df["align"])]
    keep = ["Nearest", "Metashape mesh", "MiDaS (local)", "DPT (local)", "Marigold (global)", "Marigold (local)"]
    df = df[df["label"].isin(keep)]
    order = ["<40%", "40-70%", ">70%"]
    g = df.groupby(["hole_bin", "label"])["abs_rel"].mean().unstack("label").reindex(order).dropna(how="all")
    g = g[[k for k in keep if k in g.columns]]
    ax = g.plot.bar(figsize=(7, 4), rot=0)
    ax.set_xlabel("Metashape hole ratio")
    ax.set_ylabel("AbsRel in holes (lower is better)")
    ax.legend(fontsize=8)
    path = out / "E4_holebin_absrel.png"
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    print("saved", path)


def table(out: Path):
    df = pd.read_csv(out / "summary_method.csv")
    t_path = out / "timing_summary.csv"
    if t_path.exists():
        t = pd.read_csv(t_path).groupby("method")["mean"].mean().rename("ms")
        df = df.merge(t, left_on="method", right_index=True, how="left")
    md = df.to_markdown(index=False, floatfmt=".3f")
    (out / "E1_table.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["panel", "bars", "table"])
    ap.add_argument("--root", default="final_data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--scene")
    ap.add_argument("--name")
    ap.add_argument("--align", default="local")
    a = ap.parse_args()
    if a.what == "panel":
        panel(Path(a.root), a.scene, a.name, Path(a.out), align=a.align)
    elif a.what == "bars":
        bars(Path(a.out))
    else:
        table(Path(a.out))


if __name__ == "__main__":
    main()
