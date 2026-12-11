"""Dose-response graphic for Dacinostat in MCF7.

Per-cell response scores (projection onto the drug-vs-vehicle direction
in the 200-gene space) at each dose. Shows the dose-expression
relationship: the whole population shifts together, graded with dose,
with no resistant subgroup left behind.

Usage (from the project root):
    .venv/bin/python scripts/analysis/dacinostat/dose_response.py
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores",
                   default="results/single_cell/dacinostat/dacinostat_scores.csv",
                   help="per-cell scores from explore_single_cell.py")
    p.add_argument("--out",
                   default="results/single_cell/dacinostat/dacinostat_dose_response.png")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    s = pd.read_csv(args.scores)

    # Order doses; x is log10(nM), vehicle placed at 0.
    order = ["vehicle", "10nM", "100nM", "1000nM", "10000nM"]
    labels = ["vehicle", "10", "100", "1000", "10000"]
    xpos = np.array([0, 1, 2, 3, 4], dtype=float)
    groups = [s[s["group"] == g]["score"].to_numpy() for g in order]
    medians = np.array([np.median(g) for g in groups])
    q25 = np.array([np.quantile(g, 0.25) for g in groups])
    q75 = np.array([np.quantile(g, 0.75) for g in groups])

    veh_q95 = float(np.quantile(s[s["group"] == "vehicle"]["score"], 0.95))
    half_effect = 8.4  # half of the top-dose median (~17.0)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    parts = ax.violinplot(groups, positions=xpos, widths=0.62,
                          showmeans=False, showmedians=False,
                          showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor("#5DAFDB")
        pc.set_edgecolor("#052049")
        pc.set_alpha(0.55)
    # Median line (the dose-response curve) with IQR bars.
    ax.errorbar(xpos, medians, yerr=[medians - q25, q75 - medians],
                fmt="-o", color="#052049", ecolor="#052049",
                elinewidth=1.5, capsize=4, markersize=7,
                markerfacecolor="#058488", markeredgecolor="#052049",
                label="Median score (IQR)")
    # Reference lines.
    ax.axhline(veh_q95, color="#F26D04", linestyle="--", linewidth=1.2,
               label=f"Vehicle q95 ({veh_q95:.1f})")
    ax.axhline(half_effect, color="#6EA400", linestyle=":", linewidth=1.2,
               label=f"Half effect ({half_effect})")
    for x, m in zip(xpos, medians):
        ax.text(x, m + 1.1, f"{m:.1f}", ha="center", va="bottom",
                fontsize=9, color="#052049", fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Dacinostat dose (nM, log scale)", fontsize=11)
    ax.set_ylabel("Per-cell response score", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(-0.6, 4.6)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("Wrote", args.out)
    print("medians:", dict(zip(order, np.round(medians, 2))))
    print("vehicle q95:", round(veh_q95, 2))


if __name__ == "__main__":
    main()
