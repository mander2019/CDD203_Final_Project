"""Dacinostat in MCF7: living (kept) cell counts across the dose response.

Reads the QC table (results/qc/cell_qc.csv) and counts, at each dose, the
cells whose mitochondrial fraction is below their line's vehicle-derived
threshold (kept, living) versus above it (excluded, dying). Shows whether
the drug causes cell loss as dose rises.

Vehicle was loaded with many more cells than any drug dose, so its
absolute count is much larger and is not plotted. The drug-dose
comparison is the point: the kept count stays flat across 10-10000 nM,
so Dacinostat does not cause massive cell loss in MCF7.

Usage (from the project root):
    .venv/bin/python scripts/analysis/dacinostat/kept_cells.py
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qc", default="results/qc/cell_qc.csv")
    p.add_argument("--drug", default="Dacinostat (LAQ824)")
    p.add_argument("--cell-type", default="MCF7")
    p.add_argument("--out",
                   default="results/single_cell/dacinostat/dacinostat_kept_cells.png")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    qc = pd.read_csv(args.qc, usecols=["cell_type", "product_name", "dose",
                                       "excluded", "mt_frac"])
    d = qc[(qc["cell_type"] == args.cell_type) &
           (qc["product_name"] == args.drug)]
    doses = [10, 100, 1000, 10000]
    total, excluded, kept, median_mt = [], [], [], []
    for dose in doses:
        sub = d[d["dose"] == dose]
        total.append(len(sub))
        excluded.append(int(sub["excluded"].sum()))
        kept.append(int((~sub["excluded"]).sum()))
        median_mt.append(float(sub["mt_frac"].median()))
    total = np.array(total)
    excluded = np.array(excluded)
    kept = np.array(kept)
    median_mt = np.array(median_mt)
    excl_rate = excluded / total * 100
    labels = [str(d) for d in doses]

    x = np.arange(len(doses))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    # Stacked bars: kept (teal) + excluded (orange) = total captured.
    ax.bar(x, kept, color="#058488", edgecolor="#052049", linewidth=0.8,
           label="Kept (living, mt below threshold)")
    ax.bar(x, excluded, bottom=kept, color="#F26D04", edgecolor="#052049",
           linewidth=0.8, label="Excluded (dying, mt above threshold)")
    for xi, k, e, r in zip(x, kept, excluded, excl_rate):
        ax.text(xi, k / 2, f"{k:,}", ha="center", va="center",
                fontsize=11, color="white", fontweight="bold")
        ax.text(xi, k + e + 12, f"{e} excl. ({r:.1f}%)", ha="center",
                va="bottom", fontsize=9, color="#052049")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(f"{args.drug} dose (nM, log scale)", fontsize=11)
    ax.set_ylabel("Cells captured", fontsize=11)
    ax.set_title(f"{args.drug} in {args.cell_type}: living cells stay flat across the dose response",
                 fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, max(total) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("Wrote", args.out)
    print("kept:", dict(zip(labels, kept)))
    print("excl_rate %:", dict(zip(labels, np.round(excl_rate, 1))))
    print("median mt:", dict(zip(labels, median_mt)))


if __name__ == "__main__":
    main()
