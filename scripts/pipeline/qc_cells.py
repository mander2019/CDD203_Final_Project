#!/usr/bin/env python3
"""Quality-check every cell before any averaging.

Reads the source .h5ad in backed mode, in batches, and computes one row
of per-cell quality numbers for all 581,777 cells:

- total_counts: total UMIs seen in the cell
- n_genes: how many genes have at least one count
- mt_counts / mt_frac: counts from mitochondrial genes (MT-*) and their
  share of the cell's total, the dying-cell signal
- size_factor: the file's own per-cell factor, carried along for comparison

Exclusion rule: a cell is excluded only when its mitochondrial share sits
above the threshold for its own cell line. That threshold is derived
from the untreated vehicle cells of that line, not from a textbook
number: vehicle median + 3 x 1.4826 x MAD of the vehicle mitochondrial
share. Vehicle cells are the healthy reference for these exact lines
under these exact conditions, so the cutoff comes from this dataset.

Fixed cutoffs for genes or counts were deliberately left out. Checked
Dec 10, 2026, they are arbitrary lines through smooth distributions with
no natural break: the lowest total count anywhere is 496, so a 500-count
cutoff catches 179 cells while 18,403 sit just above it, and neither
200 genes nor 7,000 genes marks a break in the gene-count distribution.
The multiplier 3 is a standard outlier convention, not something the
data picked; the center and spread it multiplies come from the data.

The summary compares the numbers along two axes: drugged vs vehicle,
and cell line vs cell line (A549, K562, MCF7), so it shows whether
treated cells actually sit above the healthy distribution, and by how
much.

Outputs:
- results/qc/cell_qc.csv: one row per cell with the numbers and the
  exclusion flag
- results/qc/cell_qc_summary.md: medians overall and per cell line, plus
  how many cells the threshold catches

Usage:
    python scripts/qc_cells.py data/sciplex3.h5ad
    python scripts/qc_cells.py data/sciplex3.h5ad --mad-k 3.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

BATCH = 20_000


def summarise(df: pd.DataFrame, label: str) -> str:
    """One block of medians and exclusion counts for a set of cells."""
    lines = [f"### {label} ({len(df):,} cells)", ""]
    for col in ["total_counts", "n_genes", "mt_frac"]:
        s = df[col]
        lines.append(
            f"- {col}: median {s.median():.2f}, "
            f"1st pct {s.quantile(0.01):.2f}, 99th pct {s.quantile(0.99):.2f}"
        )
    lines.append("")
    n_excluded = int(df["excluded"].sum())
    lines.append(f"- excluded (above mt threshold): {n_excluded:,} cells ({100 * n_excluded / len(df):.1f}%)")
    n_kept = int((~df["excluded"]).sum())
    lines.append(f"- kept: {n_kept:,} cells ({100 * n_kept / len(df):.1f}%)")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to the source .h5ad file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/qc"),
        help="Where to write the QC table and summary (default: %(default)s)",
    )
    parser.add_argument(
        "--mad-k",
        type=float,
        default=3.0,
        help="Outlier multiplier on the vehicle MAD (default: %(default)s)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    adata = ad.read_h5ad(args.input, backed="r")
    try:
        n_cells = adata.n_obs
        gene_names = np.array(adata.var_names)
        mt_idx = np.array(
            [i for i, g in enumerate(gene_names) if str(g).startswith("MT-")]
        )
        print(f"Cells: {n_cells:,}; mitochondrial genes: {len(mt_idx)}")

        obs = adata.obs[
            ["cell_type", "product_name", "product_dose", "dose", "replicate", "size_factor"]
        ].copy()
        obs["total_counts"] = 0
        obs["n_genes"] = 0
        obs["mt_counts"] = 0

        for start in range(0, n_cells, BATCH):
            stop = min(start + BATCH, n_cells)
            block = adata.X[start:stop, :]
            # Keep the block sparse: densifying 20k x 58k rows would
            # need several GB per batch.
            if hasattr(block, "sum") and not isinstance(block, np.ndarray):
                total = np.asarray(block.sum(axis=1)).ravel()
                n_genes = np.asarray(block.getnnz(axis=1)).ravel()
                mt = (
                    np.asarray(block[:, mt_idx].sum(axis=1)).ravel()
                    if len(mt_idx)
                    else np.zeros(stop - start)
                )
            else:
                block = np.asarray(block)
                total = block.sum(axis=1)
                n_genes = (block > 0).sum(axis=1)
                mt = block[:, mt_idx].sum(axis=1) if len(mt_idx) else np.zeros(stop - start)
            obs.iloc[start:stop, obs.columns.get_loc("total_counts")] = total
            obs.iloc[start:stop, obs.columns.get_loc("n_genes")] = n_genes
            obs.iloc[start:stop, obs.columns.get_loc("mt_counts")] = mt
            if (start // BATCH) % 5 == 0:
                print(f"  processed {stop:,} / {n_cells:,} cells")
    finally:
        adata.file.close()

    obs["mt_frac"] = obs["mt_counts"] / obs["total_counts"].replace(0, np.nan)

    # Vehicle-informed mitochondrial thresholds, one per cell line.
    # Vehicle cells are the untreated, healthy reference for that line.
    obs["is_vehicle"] = obs["product_name"] == "Vehicle"
    vehicle_thresholds = {}
    for line, sub in obs.groupby("cell_type"):
        veh = sub.loc[sub["is_vehicle"], "mt_frac"].dropna()
        med = float(veh.median())
        mad = float((veh - med).abs().median())
        vehicle_thresholds[line] = {
            "median": med,
            "mad": mad,
            "threshold": med + args.mad_k * 1.4826 * mad,
            "p95": float(veh.quantile(0.95)),
            "p99": float(veh.quantile(0.99)),
        }
    obs["mt_vehicle_threshold"] = (
        obs["cell_type"]
        .map({k: v["threshold"] for k, v in vehicle_thresholds.items()})
        .astype(float)
    )
    obs["excluded"] = obs["mt_frac"] > obs["mt_vehicle_threshold"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / "cell_qc.csv"
    obs.to_csv(table_path, index_label="cell_id")
    print(f"Wrote {len(obs):,} rows to {table_path}")

    parts = [
        "# Cell QC summary",
        "",
        f"Source: {args.input}",
        f"Exclusion: cells above their cell line's vehicle threshold "
        f"(vehicle median + {args.mad_k} x 1.4826 x MAD of the vehicle "
        f"mitochondrial share)",
        "",
        "## Vehicle-informed mitochondrial thresholds (per cell line)",
        "",
        "Threshold = vehicle median + K x 1.4826 x MAD of the vehicle "
        "mitochondrial share. Vehicle cells are the untreated reference.",
        "",
    ]
    for line, t in vehicle_thresholds.items():
        drugged = obs[(obs["cell_type"] == line) & (~obs["is_vehicle"])]
        veh = obs[(obs["cell_type"] == line) & (obs["is_vehicle"])]
        parts.append(
            f"- {line}: vehicle median {t['median']:.3f}, MAD {t['mad']:.3f}, "
            f"threshold {t['threshold']:.3f}, vehicle p95 {t['p95']:.3f}, "
            f"p99 {t['p99']:.3f}; "
            f"{100 * float(drugged['excluded'].mean()):.1f}% of drugged cells "
            f"above threshold vs "
            f"{100 * float(veh['excluded'].mean()):.1f}% of vehicle cells"
        )
    parts.append("")
    parts.append(summarise(obs, "All cells"))
    for line, sub in obs.groupby("cell_type"):
        parts.append(summarise(sub, f"Cell line {line}"))
    parts.append("## Drugged vs vehicle, by cell line")
    parts.append("")
    for (line, is_vehicle), sub in obs.groupby(["cell_type", "is_vehicle"]):
        parts.append(summarise(sub, f"{line} - {'Vehicle' if is_vehicle else 'Drugged'}"))

    summary_path = args.output_dir / "cell_qc_summary.md"
    summary_path.write_text("\n".join(parts))
    print("\n".join(parts))
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
