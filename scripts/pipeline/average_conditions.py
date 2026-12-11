#!/usr/bin/env python3
"""Average normalized cells into per-condition profiles and compute response.

Reads results/normalized/normalized.h5ad (kept cells, log-normalized).
For each condition (cell line x drug-dose):
- mean of the normalized values across the condition's cells, each cell
  counting equally
- the same mean per replicate, to check replicate agreement

Response is the condition mean minus the same-line vehicle mean, which
in log space is the log fold change. Vehicle rows are zero by
construction. The subtraction lives in this script rather than a
separate one: it takes seconds, its only input is the averaged table,
and its only check is true by construction.

Genes are filtered to those detected in at least --min-cell-frac of kept
cells. Thin conditions (under 50 cells) are kept and flagged, with their
cell count carried alongside so later steps can weight or drop them.

Outputs:
- results/averaged/averaged.h5ad: conditions x kept genes, X = mean log
  expression, layers["response"] = log fold change vs same-line vehicle
- results/averaged/average_summary.md: validation and sanity checks

Usage:
    python scripts/average_conditions.py results/normalized/normalized.h5ad
    python scripts/average_conditions.py results/normalized/normalized.h5ad --min-cell-frac 0.01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to the normalized .h5ad file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/averaged/averaged.h5ad"),
        help="Where to write the condition table (default: %(default)s)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/averaged/average_summary.md"),
        help="Where to write the validation summary (default: %(default)s)",
    )
    parser.add_argument(
        "--min-cell-frac",
        type=float,
        default=0.01,
        help="Keep genes detected in at least this fraction of kept cells (default: %(default)s)",
    )
    parser.add_argument("--thin-cells", type=int, default=50,
                        help="Conditions with fewer cells than this are flagged thin (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=20_000)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    ndata = ad.read_h5ad(args.input, backed="r")
    try:
        obs = ndata.obs
        n_cells, n_genes = ndata.shape
        print(f"Cells: {n_cells:,}; genes: {n_genes:,}")

        # One condition per cell line x drug-dose combination.
        cond_keys = obs.groupby(["cell_type", "product_dose"], observed=True)
        cond_list = []
        cond_code = np.zeros(n_cells, dtype=np.int32)
        for i, ((line, pdose), idx) in enumerate(cond_keys.indices.items()):
            sub = obs.iloc[idx]
            cond_code[idx] = i
            cond_list.append(
                {
                    "cell_type": line,
                    "product_name": sub["product_name"].iloc[0],
                    "product_dose": pdose,
                    "dose": float(sub["dose"].iloc[0]),
                    "n_cells": len(idx),
                    "n_rep1": int((sub["replicate"] == "rep1").sum()),
                    "n_rep2": int((sub["replicate"] == "rep2").sum()),
                    "is_vehicle": bool((sub["product_name"] == "Vehicle").all()),
                }
            )
        cond = pd.DataFrame(cond_list)
        cond["thin"] = cond["n_cells"] < args.thin_cells
        n_cond = len(cond)
        print(f"Conditions: {n_cond:,}")
        rep1_code = (obs["replicate"].to_numpy() == "rep1")
        rep2_code = ~rep1_code

        # Single pass: per-condition sums (overall and per replicate) and
        # per-gene detection counts across kept cells.
        sums = np.zeros((n_cond, n_genes), dtype=np.float32)
        sums_r1 = np.zeros((n_cond, n_genes), dtype=np.float32)
        sums_r2 = np.zeros((n_cond, n_genes), dtype=np.float32)
        detected = np.zeros(n_genes, dtype=np.int64)
        for start in range(0, n_cells, args.batch_size):
            stop = min(start + args.batch_size, n_cells)
            block = ndata.X[start:stop, :]
            detected += block.getnnz(axis=0)
            codes = cond_code[start:stop]
            r1 = rep1_code[start:stop]
            for c in np.unique(codes):
                rows = np.flatnonzero(codes == c)
                sub = block[rows, :]
                sums[c] += np.asarray(sub.sum(axis=0)).ravel().astype(np.float32)
                if r1[rows].any():
                    sums_r1[c] += np.asarray(sub[r1[rows], :].sum(axis=0)).ravel().astype(np.float32)
                if (~r1[rows]).any():
                    sums_r2[c] += np.asarray(sub[~r1[rows], :].sum(axis=0)).ravel().astype(np.float32)
            if (start // args.batch_size) % 5 == 0:
                print(f"  processed {stop:,} / {n_cells:,} cells")

        counts = cond["n_cells"].to_numpy(dtype=np.float32)
        counts_r1 = cond["n_rep1"].to_numpy(dtype=np.float32)
        counts_r2 = cond["n_rep2"].to_numpy(dtype=np.float32)
        means = sums / counts[:, None]
        means_r1 = np.divide(sums_r1, counts_r1[:, None], out=np.zeros_like(sums_r1), where=counts_r1[:, None] > 0)
        means_r2 = np.divide(sums_r2, counts_r2[:, None], out=np.zeros_like(sums_r2), where=counts_r2[:, None] > 0)

        # Gene filter: detected in at least this share of kept cells.
        keep_gene = detected >= args.min_cell_frac * n_cells
        n_genes_kept = int(keep_gene.sum())
        print(f"Genes kept: {n_genes_kept:,} of {n_genes:,}")
        means = means[:, keep_gene].astype(np.float32)
        means_r1 = means_r1[:, keep_gene]
        means_r2 = means_r2[:, keep_gene]

        # Response: condition mean minus the same-line vehicle mean.
        vehicle_mean = {}
        for line, sub in cond.groupby("cell_type"):
            veh_rows = np.flatnonzero((cond["cell_type"] == line) & cond["is_vehicle"])
            vehicle_mean[str(line)] = means[veh_rows[0]]
        response = np.zeros_like(means)
        for i, line in enumerate(cond["cell_type"]):
            response[i] = means[i] - vehicle_mean[str(line)]

        # Replicate agreement: per-condition correlation of the rep1 and
        # rep2 mean profiles, over kept genes.
        rep_corr = np.full(n_cond, np.nan)
        both_reps = (cond["n_rep1"] > 0) & (cond["n_rep2"] > 0)
        for i in np.flatnonzero(both_reps.to_numpy()):
            a, b = means_r1[i], means_r2[i]
            if np.std(a) > 0 and np.std(b) > 0:
                rep_corr[i] = float(np.corrcoef(a, b)[0, 1])
        cond["rep_corr"] = rep_corr
        veh_check = {}
        for line in vehicle_mean:
            i = int(np.flatnonzero((cond["cell_type"] == line) & cond["is_vehicle"])[0])
            diff = np.abs(means_r1[i] - means_r2[i])
            veh_check[line] = {"median_abs_diff": float(np.median(diff)), "max_abs_diff": float(diff.max())}

        var_out = ndata.var[keep_gene].copy()
    finally:
        ndata.file.close()

    obs_out = cond.copy()
    out = ad.AnnData(X=csr_matrix(means), obs=obs_out, var=var_out)
    out.layers["response"] = csr_matrix(response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(args.output)
    print(f"Wrote {out.n_obs:,} conditions x {out.n_vars:,} genes to {args.output}")

    both = rep_corr[both_reps.to_numpy()]
    lines = [
        "# Averaging summary",
        "",
        f"Source: {args.input}",
        f"Output: {args.output}",
        "",
        f"- Cells averaged: {n_cells:,}",
        f"- Conditions: {n_cond:,}",
        f"- Genes in source file: {n_genes:,}",
        f"- Genes kept (detected in at least {args.min_cell_frac:.0%} of cells): {n_genes_kept:,}",
        f"- Thin conditions (under {args.thin_cells} cells): {int(cond['thin'].sum())}; "
        f"under 20 cells: {int((cond['n_cells'] < 20).sum())}",
        "",
        "## Replicate agreement",
        "",
        f"- Conditions with cells in both replicates: {int(both_reps.sum())} of {n_cond:,}",
        f"- Conditions with one replicate only: {int((~both_reps).sum())}",
        f"- Per-condition correlation of rep1 vs rep2 mean profiles: "
        f"median {float(np.nanmedian(both)):.3f}, 1st pct {float(np.nanpercentile(both, 1)):.3f}, "
        f"min {float(np.nanmin(both)):.3f}",
        f"- Conditions with correlation under 0.9: {int((both < 0.9).sum())}",
        "",
        "## Vehicle check (rep1 vs rep2 vehicle mean, per line)",
        "",
    ]
    for line, v in sorted(veh_check.items()):
        lines.append(
            f"- {line}: median abs difference {v['median_abs_diff']:.4f}, "
            f"max abs difference {v['max_abs_diff']:.4f}"
        )
    lines += [
        "",
        "## Response table",
        "",
        f"- Response range (log fold change vs same-line vehicle): "
        f"min {float(response.min()):.2f}, max {float(response.max()):.2f}",
        f"- Vehicle rows are zero by construction (max abs: "
        f"{float(np.abs(response[cond['is_vehicle'].to_numpy()]).max()):.2e})",
        "",
    ]
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Summary written to {args.summary}")


if __name__ == "__main__":
    main()
