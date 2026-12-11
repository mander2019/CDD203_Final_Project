"""Four genes of interest: how their expression changes with Dacinostat dose.

Pulls Dacinostat MCF7 cells at all four doses plus vehicle MCF7 cells
from the normalized file (h5py only, surgical reads). For each of the
200 preselected genes computes mean log expression and detection rate
at each dose. Picks the top 3 up-regulated genes and the top
down-regulated gene by shift (top-dose mean minus vehicle mean), then
plots mean expression vs dose for those four genes.

Usage (from the project root):
    .venv/bin/python scripts/dacinostat_four_genes.py
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from common.h5io import decode_str_array, read_cat_col, read_csr_rows
import argparse
import csv

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="results/normalized/normalized.h5ad")
    p.add_argument("--genes", default="results/mechanism/selected_genes.csv")
    p.add_argument("--drug", default="Dacinostat (LAQ824)")
    p.add_argument("--cell-type", default="MCF7")
    p.add_argument("--outdir", default="results/single_cell/dacinostat")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(args.genes, newline="") as fh:
        genes = [row["gene"] for row in csv.DictReader(fh)]

    f = h5py.File(args.data, "r")
    var_index = decode_str_array(f["var/index/values"][:])
    gene_to_col = {g: i for i, g in enumerate(var_index)}
    pairs = sorted((gene_to_col[g], g) for g in genes)
    gene_cols = np.array([c for c, _ in pairs], dtype=np.int64)
    gene_names = [g for _, g in pairs]

    cell_type = read_cat_col(f, "cell_type")
    product = read_cat_col(f, "product_name")
    dose = f["obs/dose"][:]
    is_vehicle = f["obs/is_vehicle"][:]

    # Dacinostat MCF7 at each dose + vehicle MCF7.
    doses = [0, 10, 100, 1000, 10000]
    dose_labels = ["vehicle", "10nM", "100nM", "1000nM", "10000nM"]
    mats = {}
    ns = {}
    for d, lab in zip(doses, dose_labels):
        if d == 0:
            mask = (cell_type == args.cell_type) & (is_vehicle == True)
        else:
            mask = (cell_type == args.cell_type) & (product == args.drug) & (dose == d)
        idx = np.where(mask)[0]
        ns[lab] = len(idx)
        mats[lab] = read_csr_rows(f, idx, gene_cols)
    f.close()

    # Mean log expression and detection rate per gene per dose.
    means = {}
    dets = {}
    for lab in dose_labels:
        m = mats[lab]
        means[lab] = m.mean(axis=0)
        dets[lab] = (m > 0).mean(axis=0)

    # Shift: top dose minus vehicle.
    shift = means["10000nM"] - means["vehicle"]
    order_up = np.argsort(-shift)
    order_down = np.argsort(shift)
    # Top 3 up, top 1 down.
    pick_idx = list(order_up[:3]) + [order_down[0]]
    pick_names = [gene_names[i] for i in pick_idx]
    pick_shifts = [shift[i] for i in pick_idx]
    print("Picked genes (top 3 up + top 1 down):")
    for name, sh in zip(pick_names, pick_shifts):
        print(f"  {name}: shift {sh:+.2f}")
    print("n cells per dose:", ns)

    # Save a table of the four genes.
    out_csv = os.path.join(args.outdir, "dacinostat_four_genes.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", "shift_top_minus_vehicle"] +
                   [f"mean_{lab}" for lab in dose_labels] +
                   [f"det_{lab}" for lab in dose_labels])
        for i, name in zip(pick_idx, pick_names):
            w.writerow([name, f"{shift[i]:.3f}"] +
                       [f"{means[lab][i]:.3f}" for lab in dose_labels] +
                       [f"{dets[lab][i]:.3f}" for lab in dose_labels])
    print("Wrote", out_csv)

    # Plot: 2x2 panels, mean log expression vs dose (log x).
    xpos = np.array([0, 1, 2, 3, 4], dtype=float)
    xlabels = ["vehicle", "10", "100", "1000", "10000"]
    colors = ["#058488", "#058488", "#058488", "#F26D04"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.ravel()
    for ax, name, i, c in zip(axes, pick_names, pick_idx, colors):
        y = np.array([means[lab][i] for lab in dose_labels])
        d = np.array([dets[lab][i] for lab in dose_labels])
        ax.plot(xpos, y, "-o", color=c, markersize=7,
                markerfacecolor=c, markeredgecolor="#052049")
        # One-line label above each point: mean and detection. Labels
        # are short enough that adjacent points do not collide.
        for x, yy, dd in zip(xpos, y, d):
            ax.text(x, yy + 0.18, f"{yy:.2f} ({dd:.0%})", ha="center",
                    va="bottom", fontsize=7.5, color="#052049")
        # Give the top label room.
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))
        ax.set_xticks(xpos)
        ax.set_xticklabels(xlabels)
        ax.set_xlabel("Dacinostat dose (nM, log scale)", fontsize=9)
        ax.set_ylabel("Mean log expression", fontsize=9)
        ax.set_title(f"{name}  (shift {shift[i]:+.2f})", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlim(-0.5, 4.5)
    fig.suptitle("Dacinostat in MCF7: four genes across the dose response",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(args.outdir, "dacinostat_four_genes.png")
    fig.savefig(out_png, dpi=150)
    print("Wrote", out_png)


if __name__ == "__main__":
    main()
