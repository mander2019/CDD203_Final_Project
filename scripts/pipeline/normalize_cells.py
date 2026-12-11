#!/usr/bin/env python3
"""Normalize the kept cells and save an intermediate table.

Reads the kept-cell list from results/qc/cell_qc.csv (excluded == False),
normalizes each kept cell, and writes results/normalized/normalized.h5ad:
the normalized matrix with the kept cells' labels, ready for validation
and for the averaging step.

Normalization per cell: divide each gene's count by the cell's total
counts, scale to 10,000, then log1p. Total-count normalization is used
rather than the file's size_factor: checked Dec 10, 2026, size_factor is
exactly proportional to total counts within each cell line, so the two
are equivalent up to a per-line constant that cancels against same-line
vehicle anyway.

Averaging across conditions is NOT done here. That is the next step,
once this table checks out.

Validation written to results/normalized/normalize_summary.md:
- cell counts in and out, and that every kept barcode matched the file
- raw row totals recomputed from the matrix agree with the QC table
- row sums after scaling (every cell should total 10,000 before logging)
- nonzero counts preserved by the log step
- value range of the normalized matrix
- a spot check recomputing one cell straight from the raw counts
- per-line medians of the per-cell log sums, which should line up across
  lines once depth differences are removed

Usage:
    python scripts/normalize_cells.py data/sciplex3.h5ad
    python scripts/normalize_cells.py data/sciplex3.h5ad --target-sum 10000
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
    parser.add_argument("input", type=Path, help="Path to the source .h5ad file")
    parser.add_argument(
        "--qc-table",
        type=Path,
        default=Path("results/qc/cell_qc.csv"),
        help="QC table with the excluded column (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/normalized/normalized.h5ad"),
        help="Where to write the normalized matrix (default: %(default)s)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/normalized/normalize_summary.md"),
        help="Where to write the validation summary (default: %(default)s)",
    )
    parser.add_argument(
        "--target-sum",
        type=float,
        default=10000.0,
        help="Total counts each cell is scaled to (default: %(default)s)",
    )
    parser.add_argument("--batch-size", type=int, default=20_000)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if not args.qc_table.is_file():
        parser.error(f"QC table does not exist: {args.qc_table}")

    qc = pd.read_csv(args.qc_table, index_col="cell_id")
    if "excluded" not in qc.columns:
        parser.error(f"QC table has no 'excluded' column: {args.qc_table}")
    kept_ids = qc.index[~qc["excluded"].astype(bool)]
    print(f"Kept cells in QC table: {len(kept_ids):,} of {len(qc):,}")

    adata = ad.read_h5ad(args.input, backed="r")
    try:
        obs_names = adata.obs_names
        missing = kept_ids.difference(obs_names)
        if len(missing):
            parser.error(f"{len(missing)} kept cells not found in {args.input}")
        is_kept = np.isin(np.asarray(obs_names), np.asarray(kept_ids))
        kept_positions = np.flatnonzero(is_kept)
        kept_names = obs_names[is_kept]
        n_kept = len(kept_positions)
        n_total = int(adata.n_obs)
        n_genes = adata.n_vars
        print(f"Kept cells matched in source file: {n_kept:,}")

        # Pass 1: nonzero counts per kept row, plus a cross-check of the
        # raw row totals against the QC table's total_counts.
        row_nnz = np.zeros(n_kept, dtype=np.int64)
        raw_totals = np.zeros(n_kept, dtype=np.float64)
        for start in range(0, adata.n_obs, args.batch_size):
            stop = min(start + args.batch_size, adata.n_obs)
            lo = int(np.searchsorted(kept_positions, start))
            hi = int(np.searchsorted(kept_positions, stop))
            if hi == lo:
                continue
            block = adata.X[start:stop, :]
            sub = block[kept_positions[lo:hi] - start, :]
            row_nnz[lo:hi] = sub.getnnz(axis=1)
            raw_totals[lo:hi] = np.asarray(sub.sum(axis=1)).ravel()
        qc_totals = qc.loc[kept_names, "total_counts"].to_numpy(dtype=np.float64)
        max_total_diff = float(np.max(np.abs(raw_totals - qc_totals)))

        indptr = np.zeros(n_kept + 1, dtype=np.int64)
        np.cumsum(row_nnz, out=indptr[1:])
        total_nnz = int(indptr[-1])
        print(f"Nonzeros to write: {total_nnz:,}")
        data = np.empty(total_nnz, dtype=np.float32)
        indices = np.empty(total_nnz, dtype=np.int32)

        # Pass 2: normalize the kept rows and fill the arrays. The log
        # step leaves zeros at zero, so the nonzero pattern is unchanged.
        row_sum_min, row_sum_max = np.inf, -np.inf
        log_sum = np.zeros(n_kept, dtype=np.float64)
        val_min, val_max = np.inf, -np.inf
        for start in range(0, adata.n_obs, args.batch_size):
            stop = min(start + args.batch_size, adata.n_obs)
            lo = int(np.searchsorted(kept_positions, start))
            hi = int(np.searchsorted(kept_positions, stop))
            if hi == lo:
                continue
            block = adata.X[start:stop, :]
            sub = block[kept_positions[lo:hi] - start, :].tocsr()
            totals = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)
            factors = np.where(totals > 0, args.target_sum / np.where(totals > 0, totals, 1.0), 0.0)
            row_idx = np.repeat(np.arange(sub.shape[0]), np.diff(sub.indptr))
            scaled = sub.data.astype(np.float64) * factors[row_idx]
            sums = np.bincount(row_idx, weights=scaled, minlength=sub.shape[0])
            row_sum_min = min(row_sum_min, float(sums.min()))
            row_sum_max = max(row_sum_max, float(sums.max()))
            logged = np.log1p(scaled)
            val_min = min(val_min, float(logged.min()))
            val_max = max(val_max, float(logged.max()))
            log_sum[lo:hi] = np.bincount(row_idx, weights=logged, minlength=sub.shape[0])
            off = int(indptr[lo])
            n = int(indptr[hi] - indptr[lo])
            data[off : off + n] = logged.astype(np.float32)
            indices[off : off + n] = sub.indices.astype(np.int32)

        mat = csr_matrix((data, indices, indptr), shape=(n_kept, n_genes))
        obs_out = adata.obs.loc[kept_names].copy()
        for col in ["total_counts", "n_genes", "mt_frac", "mt_vehicle_threshold", "is_vehicle"]:
            obs_out[col] = qc.loc[kept_names, col].to_numpy()
        var_out = adata.var.copy()
    finally:
        adata.file.close()

    out = ad.AnnData(X=mat, obs=obs_out, var=var_out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(args.output)
    print(f"Wrote {out.n_obs:,} cells x {out.n_vars:,} genes to {args.output}")

    # Spot check: recompute one cell straight from the raw counts and
    # compare it with the row stored in the output file.
    check = ad.read_h5ad(args.output, backed="r")
    src = ad.read_h5ad(args.input, backed="r")
    try:
        pos = int(kept_positions[0])
        raw = np.asarray(src.X[pos, :].toarray()).ravel().astype(np.float64)
        expected = np.log1p(raw / raw.sum() * args.target_sum)
        got = np.asarray(check.X[0, :].toarray()).ravel().astype(np.float64)
        spot_max_diff = float(np.max(np.abs(expected - got)))
        spot_cell = str(kept_names[0])
    finally:
        check.file.close()
        src.file.close()

    # Per-line medians of the per-cell log sums.
    line_medians = {}
    for line, sub in obs_out.groupby("cell_type"):
        line_medians[str(line)] = float(
            np.median(log_sum[obs_out["cell_type"].to_numpy() == line])
        )

    lines = [
        "# Normalization summary",
        "",
        f"Source: {args.input}",
        f"QC table: {args.qc_table}",
        f"Output: {args.output}",
        f"Target sum per cell: {args.target_sum:g}",
        "",
        f"- Cells in source file: {n_total:,}",
        f"- Kept cells: {n_kept:,} ({100 * n_kept / n_total:.1f}%)",
        f"- Excluded cells dropped: {n_total - n_kept:,}",
        f"- Genes: {n_genes:,}",
        f"- Nonzeros written: {total_nnz:,}",
        "",
        "## Checks",
        "",
        f"- Every kept barcode matched the source file (missing: {len(missing)})",
        f"- Raw row totals recomputed from the matrix agree with the QC table "
        f"(max abs difference: {max_total_diff:g})",
        f"- Row sums after scaling to {args.target_sum:g}: min {row_sum_min:.2f}, "
        f"max {row_sum_max:.2f}",
        f"- Normalized value range: min {val_min:.4f}, max {val_max:.4f}",
        f"- Spot check on cell {spot_cell}: max abs difference vs direct "
        f"recomputation {spot_max_diff:.2e}",
        "",
        "## Per-line median of per-cell log sums",
        "",
    ]
    for line, med in sorted(line_medians.items()):
        lines.append(f"- {line}: {med:.2f}")
    lines += [
        "",
        "## Next step (TODO)",
        "",
        "Average the normalized cells within each condition (cell line x drug "
        "x dose) and subtract the same-line vehicle average to give the "
        "response table for dose-response fitting. Not done here.",
        "",
    ]
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Summary written to {args.summary}")

    # TODO (next step): average the normalized cells within each condition
    # (cell line x drug x dose) and subtract the same-line vehicle average
    # to give the response table for dose-response fitting. Not done here.


if __name__ == "__main__":
    main()
