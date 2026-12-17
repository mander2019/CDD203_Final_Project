"""Toxicity analysis: are cells dying, and at what dose?

Uses the per-cell QC table only, no gene-level analysis. Two signals
per condition (cell line x drug x dose):

- flag rate: fraction of captured cells above the line's
  vehicle-derived mitochondrial threshold (dying proxy)
- yield: captured cells relative to the line's median condition size
  at 10 nM (cell-loss proxy; fatal conditions capture few cells, and
  at the worst doses the dying cells are gone before capture, so flag
  rate alone understates toxicity there)

Each drug-line combination gets an onset dose (first dose with flag
rate at least 20% or sustained yield collapse), a TC50 where the flag
rate crosses 50% (log-dose interpolation; most combinations never
reach it), and a category: clean, sick (10-20% flagged), yield
collapse only, toxic (20-50% flagged), or killer (50% or more).

Usage (from the project root, after qc_cells.py):
    .venv/bin/python scripts/analysis/toxicity.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOSES = [10, 100, 1000, 10000]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qc", default="results/qc/cell_qc.csv")
    p.add_argument("--outdir", default="results/toxicity")
    return p.parse_args()


def first_dose(mask):
    return DOSES[int(np.argmax(mask))] if mask.any() else None


def yield_onset(y):
    """First dose with yield at or under 25% of baseline that stays
    at or under 50% at every higher dose (sustained collapse, not a
    one-dose capture dip)."""
    for i in range(len(DOSES)):
        if y[i] <= 0.25 and (i == len(DOSES) - 1 or (y[i + 1:] <= 0.5).all()):
            return DOSES[i]
    return None


def tc50(flag):
    """Dose where flag rate crosses 50%, log-dose interpolated."""
    if flag[0] >= 0.5:
        return None, "<10"
    for i in range(len(DOSES) - 1):
        if flag[i] < 0.5 <= flag[i + 1]:
            frac = (0.5 - flag[i]) / (flag[i + 1] - flag[i])
            return float(10 ** (np.log10(DOSES[i]) + frac)), "interpolated"
    return None, ">10000"


def main():
    args = parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    qc = pd.read_csv(
        args.qc,
        usecols=["cell_type", "product_name", "dose", "total_counts",
                 "n_genes", "mt_frac", "excluded"],
    )
    print(f"cells: {len(qc):,}")

    cond = (
        qc.groupby(["cell_type", "product_name", "dose"])
        .agg(n_cells=("excluded", "size"),
             n_excluded=("excluded", "sum"),
             median_mt=("mt_frac", "median"),
             median_counts=("total_counts", "median"),
             median_genes=("n_genes", "median"))
        .reset_index()
    )
    cond["flag_rate"] = cond.n_excluded / cond.n_cells

    veh = cond[cond.product_name == "Vehicle"].set_index("cell_type")
    print("\nVehicle baseline:")
    print(veh[["n_cells", "flag_rate", "median_mt"]].round(4).to_string())

    drugs = cond[cond.product_name != "Vehicle"].copy()
    base_yield = drugs[drugs.dose == 10].groupby("cell_type").n_cells.median()
    drugs["yield_ratio"] = drugs.apply(
        lambda r: r.n_cells / base_yield[r.cell_type], axis=1)
    drugs.to_csv(out / "toxicity_by_condition.csv", index=False)

    rows = []
    for (line, drug), g in drugs.groupby(["cell_type", "product_name"]):
        g = g.set_index("dose").reindex(DOSES)
        flag = g.flag_rate.to_numpy()
        yld = g.yield_ratio.to_numpy()
        n = g.n_cells.to_numpy()
        flag_on = first_dose(flag >= 0.20)
        yield_on = yield_onset(yld)
        onsets = [d for d in (flag_on, yield_on) if d is not None]
        tc, tc_note = tc50(flag)
        max_flag = float(flag.max())
        if max_flag >= 0.5:
            category = "killer (flag>=50%)"
        elif max_flag >= 0.2:
            category = "toxic (flag 20-50%)"
        elif yield_on is not None:
            category = "yield collapse only"
        elif max_flag >= 0.1:
            category = "sick (flag 10-20%)"
        else:
            category = "clean"
        rows.append(dict(
            cell_type=line, product_name=drug, category=category,
            n_10=n[0], n_100=n[1], n_1000=n[2], n_10000=n[3],
            flag_10=flag[0], flag_100=flag[1], flag_1000=flag[2],
            flag_10000=flag[3], max_flag=max_flag,
            max_flag_dose=DOSES[int(flag.argmax())],
            yield_10000=yld[3], flag_onset_nM=flag_on,
            yield_onset_nM=yield_on,
            onset_nM=min(onsets) if onsets else None,
            tc50_nM=tc, tc50_note=tc_note))
    dl = pd.DataFrame(rows)
    dl.to_csv(out / "toxicity_by_drug_line.csv", index=False)

    print(f"\ndrug-line combos: {len(dl)}")
    print(dl.category.value_counts().to_string())
    print("\nonset dose (flag >=20% or sustained yield collapse):")
    print(dl.onset_nM.value_counts(dropna=False).sort_index().to_string())
    print("\nTC50 notes:")
    print(dl.tc50_note.value_counts().to_string())
    print("\nKillers and toxic combos:")
    sub = dl[dl.category.str.startswith(("killer", "toxic"))].sort_values(
        ["onset_nM", "max_flag"], ascending=[True, False])
    print(sub[["cell_type", "product_name", "category", "flag_10",
               "flag_100", "flag_1000", "flag_10000", "yield_10000",
               "onset_nM", "tc50_nM"]].round(3).to_string(index=False))

    # Figure: flag-rate and yield curves for onset at or below 1 uM.
    hot = dl[dl.onset_nM <= 1000]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey="row")
    for j, line in enumerate(["A549", "K562", "MCF7"]):
        for _, r in hot[hot.cell_type == line].iterrows():
            axes[0, j].plot(DOSES, [r.flag_10, r.flag_100, r.flag_1000,
                                    r.flag_10000], marker="o", alpha=0.7)
            g = (drugs[(drugs.cell_type == line)
                       & (drugs.product_name == r.product_name)]
                 .set_index("dose").reindex(DOSES))
            axes[1, j].plot(DOSES, g.yield_ratio, marker="o", alpha=0.7,
                            label=r.product_name)
        axes[0, j].axhline(0.2, color="grey", ls="--", lw=1)
        axes[0, j].set_title(line)
        axes[1, j].axhline(0.25, color="grey", ls="--", lw=1)
        axes[1, j].set_xscale("log")
        axes[1, j].set_xlabel("dose (nM)")
        axes[1, j].legend(fontsize=6, loc="lower left")
    axes[0, 0].set_ylabel("flag rate (dying proxy)")
    axes[1, 0].set_ylabel("yield vs 10 nM median")
    fig.suptitle("Toxic drugs (onset at or below 1 uM): "
                 "dying fraction and cell yield by dose")
    fig.tight_layout()
    fig.savefig(out / "toxicity_curves.png", dpi=150)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
