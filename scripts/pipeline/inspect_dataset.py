#!/usr/bin/env python3
"""Step 1: load the source file and confirm what it actually holds.

Opens the sci-Plex .h5ad in backed mode (the expression matrix is never
loaded into memory) and prints a plain summary: how many cells and genes,
which labels exist on every cell, the cell lines, drugs, doses, and
replicates, and whether the stored values look like raw counts or like
values that were already normalized.

Usage:
    python scripts/inspect_dataset.py data/sciplex3.h5ad
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np


def describe_column(obs, name: str) -> None:
    """Print one annotation column: how many distinct values, and which."""
    series = obs[name]
    values = series.dropna().unique()
    print(f"  {name}: {len(values)} distinct values")
    if len(values) <= 12:
        print(f"    {sorted(str(v) for v in values)}")
    else:
        counts = series.value_counts()
        print(f"    most common: {counts.index[0]} ({counts.iloc[0]} cells)")
        print(f"    least common: {counts.index[-1]} ({counts.iloc[-1]} cells)")


def check_stored_values(adata, n_cells: int = 30_000) -> None:
    """Sample the first cells and judge raw counts vs normalized values."""
    raw = adata.X[:n_cells, :]
    sample = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
    flat = sample.ravel()
    print("  stored dtype:", adata.X.dtype)
    print(f"  sampled {n_cells} cells: min {flat.min()}, max {flat.max()}")
    all_integer = np.all(np.equal(np.mod(flat, 1), 0))
    print("  all values are whole numbers:", bool(all_integer))
    if all_integer and flat.min() >= 0:
        print("  looks like raw counts (whole numbers, nothing below zero)")
    else:
        print("  does NOT look like raw counts; values may already be normalized")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to the source .h5ad file")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    adata = ad.read_h5ad(args.input, backed="r")
    try:
        n_cells, n_genes = adata.shape
        print(f"Cells: {n_cells:,}")
        print(f"Genes: {n_genes:,}")
        print(f"First gene names: {list(adata.var_names[:5])}")
        print()

        print("Labels on every cell:")
        for name in adata.obs.columns:
            describe_column(adata.obs, name)
        print()

        print("Stored values:")
        check_stored_values(adata)
    finally:
        adata.file.close()


if __name__ == "__main__":
    main()
