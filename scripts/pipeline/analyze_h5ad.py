#!/usr/bin/env python3
"""Summarize a single-cell AnnData (.h5ad) experiment.

The input is opened in backed mode, so the expression matrix is processed in
batches rather than loaded into memory all at once. It produces CSV tables
and a readable Markdown report for exploratory analysis; it does not perform
differential-expression testing.

What it covers:
- shape, schema, and value counts for every cell annotation, including the
  drug-dose combination column, even when it has many unique values. The
  drug column itself gets no counts file: its counts live in the master
  drug list this script also builds (see below);
- the master drug list (drug_master_list.csv): one row per drug with its
  target and pathway labels, the doses, cell lines, and replicates it
  appears in, and how many cells it has. The untreated control (Vehicle)
  is left out: it is not a drug;
- whether the stored values look like raw counts or normalized values;
- most prevalent genes (present in the most cells) and most variable genes
  (largest variance across cells), reported separately because prevalence
  is not the same as responding to a drug;
- cells per experimental condition (cell line x drug-dose), including how
  many conditions are thin and should be dropped or merged before averaging.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def find_column(columns: pd.Index, preferred: str | None, terms: tuple[str, ...]) -> str | None:
    """Return an explicitly requested column or the first sensible match."""
    if preferred:
        if preferred not in columns:
            raise ValueError(f"Column '{preferred}' was not found. Available columns: {', '.join(columns)}")
        return preferred
    lowered = {str(column).lower(): str(column) for column in columns}
    for term in terms:
        for lower, original in lowered.items():
            if term in lower:
                return original
    return None


def expression_summary(matrix, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-gene sum, sum of squares, and number of expressing cells, in batches."""
    n_cells, n_genes = matrix.shape
    sums = np.zeros(n_genes, dtype=np.float64)
    sums_sq = np.zeros(n_genes, dtype=np.float64)
    detected = np.zeros(n_genes, dtype=np.int64)
    for start in range(0, n_cells, batch_size):
        block = matrix[start : min(start + batch_size, n_cells)]
        if sparse.issparse(block):
            sums += np.asarray(block.sum(axis=0)).ravel()
            sums_sq += np.asarray(block.multiply(block).sum(axis=0)).ravel()
            detected += np.asarray((block > 0).sum(axis=0)).ravel()
        else:
            block = np.asarray(block)
            sums += block.sum(axis=0)
            sums_sq += (block * block).sum(axis=0)
            detected += (block > 0).sum(axis=0)
    return sums, sums_sq, detected


def storage_check(matrix, batch_size: int, max_cells: int = 30_000) -> dict:
    """Guess whether stored values are raw counts or already normalized.

    Raw counts are non-negative integers; normalized or log-transformed
    values are usually non-integers. Checks the first few batches only.
    """
    n_cells = min(matrix.shape[0], max_cells)
    all_integer = True
    max_value = 0.0
    min_value = 0.0
    for start in range(0, n_cells, batch_size):
        block = matrix[start : min(start + batch_size, n_cells)]
        arr = block.toarray() if sparse.issparse(block) else np.asarray(block)
        if arr.size == 0:
            continue
        max_value = max(max_value, float(arr.max()))
        min_value = min(min_value, float(arr.min()))
        if all_integer and not np.all(arr == np.floor(arr)):
            all_integer = False
    if min_value < 0:
        verdict = "values include negatives, so they are not raw counts (likely log-transformed or centered)"
    elif all_integer:
        verdict = "values are non-negative integers, so they look like raw counts"
    else:
        verdict = "values are non-integers, so they look already normalized or transformed"
    return {"dtype": str(matrix.dtype), "max_value": max_value, "min_value": min_value, "verdict": verdict}


def top_gene_table(names: pd.Index, sums: np.ndarray, detected: np.ndarray, n_cells: int, top_n: int) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "gene": names.astype(str),
            "mean_expression": sums / n_cells,
            "cells_expressing": detected,
            "percent_cells_expressing": 100 * detected / n_cells,
        }
    )
    return frame.sort_values(["percent_cells_expressing", "mean_expression"], ascending=False).head(top_n)


def top_variable_table(names: pd.Index, sums: np.ndarray, sums_sq: np.ndarray, n_cells: int, top_n: int) -> pd.DataFrame:
    mean = sums / n_cells
    var = sums_sq / n_cells - mean**2
    var = np.maximum(var, 0.0)
    frame = pd.DataFrame({"gene": names.astype(str), "mean_expression": mean, "variance": var})
    return frame.sort_values("variance", ascending=False).head(top_n)


def _join_values(series: pd.Series) -> str:
    """Join a column's distinct values, or '' when there are none."""
    values = sorted({str(v) for v in series.dropna()})
    return " | ".join(values)


def build_drug_master_list(obs: pd.DataFrame, drug_column: str) -> pd.DataFrame | None:
    """Return one row per drug, or None when the needed columns are missing.

    The untreated control (Vehicle) is left out: it is not a drug.
    """
    needed = ["target", "pathway", "pathway_level_1", "pathway_level_2", "dose", "cell_type", "replicate"]
    missing = [c for c in needed if c not in obs.columns]
    if missing:
        print(f"Skipping master drug list: missing columns {', '.join(missing)}")
        return None
    drugs = obs[obs[drug_column] != "Vehicle"]
    return (
        drugs.groupby(drug_column)
        .agg(
            target=("target", _join_values),
            pathway=("pathway", _join_values),
            pathway_level_1=("pathway_level_1", _join_values),
            pathway_level_2=("pathway_level_2", _join_values),
            doses=("dose", lambda s: ", ".join(str(int(d)) for d in sorted(s.unique()))),
            cell_lines=("cell_type", lambda s: ", ".join(sorted(s.unique()))),
            replicates=("replicate", lambda s: ", ".join(sorted(s.unique()))),
            n_cells=("dose", "size"),
        )
        .reset_index()
        .sort_values(drug_column)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to an .h5ad file")
    parser.add_argument("--output-dir", type=Path, default=Path("results/h5ad_summary"))
    parser.add_argument("--cell-type-column", help="Cell-type metadata column (auto-detected by default)")
    parser.add_argument("--group-by", help="Treatment/drug metadata column for condition counts (auto-detected by default)")
    parser.add_argument("--top-genes", type=int, default=30, help="Number of genes to report in each top list (default: 30)")
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--thin-cells", type=int, default=50, help="Conditions with fewer cells than this are counted as thin (default: 50)")
    args = parser.parse_args()

    if args.top_genes < 1 or args.batch_size < 1 or args.thin_cells < 1:
        parser.error("--top-genes, --batch-size, and --thin-cells must be positive")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(args.input, backed="r")
    try:
        obs = adata.obs.copy()
        cell_type_column = find_column(obs.columns, args.cell_type_column, ("cell_type", "celltype", "cell line", "cell_line"))
        group_column = find_column(
            obs.columns, args.group_by, ("product_name", "drug", "treatment", "compound", "perturb", "product")
        )
        dose_combo_column = find_column(obs.columns, None, ("product_dose", "drug_dose", "dose_combo"))

        # Save the entire schema plus compact value-count tables. Columns with
        # many unique values are still saved when they are the dose-combo or
        # cell-type columns, since those are the ones the analysis needs. The
        # drug column is deliberately left out: its counts are in
        # drug_master_list.csv, which this script also builds, so a counts
        # file here would only duplicate them.
        pd.DataFrame({"observation_column": obs.columns, "dtype": obs.dtypes.astype(str).values}).to_csv(
            args.output_dir / "observation_schema.csv", index=False
        )
        always_save = {c for c in (dose_combo_column, cell_type_column) if c}
        metadata_sections: list[str] = []
        for column in obs.columns:
            counts = obs[column].astype("string").fillna("<missing>").value_counts(dropna=False)
            if len(counts) <= 100 or column in always_save:
                counts.rename_axis(column).reset_index(name="cell_count").to_csv(
                    args.output_dir / f"counts_{column}.csv", index=False
                )
                metadata_sections.append(f"- `{column}`: {len(counts):,} unique values (saved `counts_{column}.csv`)")

        stored = storage_check(adata.X, args.batch_size)
        sums, sums_sq, detected = expression_summary(adata.X, args.batch_size)
        top_genes = top_gene_table(adata.var_names, sums, detected, adata.n_obs, args.top_genes)
        top_genes.to_csv(args.output_dir / "top_genes_overall.csv", index=False)
        top_variable = top_variable_table(adata.var_names, sums, sums_sq, adata.n_obs, args.top_genes)
        top_variable.to_csv(args.output_dir / "top_variable_genes.csv", index=False)

        group_counts = None
        if group_column:
            # Counts are kept for the report table only, not saved to a file:
            # drug_master_list.csv already holds the per-drug counts.
            group_counts = obs[group_column].astype("string").fillna("<missing>").value_counts().rename_axis(group_column).reset_index(name="cell_count")
            master = build_drug_master_list(obs, group_column)
            if master is not None:
                master_path = args.output_dir / "drug_master_list.csv"
                master.to_csv(master_path, index=False)
                print(f"Wrote {len(master)} drugs to {master_path}")

        cell_type_counts = None
        if cell_type_column:
            cell_type_counts = obs[cell_type_column].astype("string").fillna("<missing>").value_counts().rename_axis(cell_type_column).reset_index(name="cell_count")
            cell_type_counts.to_csv(args.output_dir / f"counts_{cell_type_column}.csv", index=False)

        # Cells per experimental condition (cell line x drug-dose combo).
        condition_stats: list[str] = []
        if cell_type_column and dose_combo_column:
            condition_counts = (
                obs.groupby([cell_type_column, dose_combo_column], observed=True)
                .size()
                .rename("cell_count")
                .reset_index()
            )
            condition_counts.to_csv(args.output_dir / "counts_condition.csv", index=False)
            counts = condition_counts["cell_count"]
            n_thin = int((counts < args.thin_cells).sum())
            n_very_thin = int((counts < 20).sum())
            condition_stats = [
                f"- Conditions ({cell_type_column} x {dose_combo_column}): {len(counts):,}",
                f"- Cells per condition: median {int(counts.median()):,}, min {int(counts.min()):,}, max {int(counts.max()):,}",
                f"- Thin conditions (under {args.thin_cells} cells): {n_thin}; under 20 cells: {n_very_thin}",
                "- Saved `counts_condition.csv`. Thin conditions should be dropped or merged before averaging cells into one profile per condition.",
            ]

        report = [
            "# AnnData exploratory summary",
            "",
            f"- **Input:** `{args.input}`",
            f"- **Cells:** {adata.n_obs:,}",
            f"- **Genes:** {adata.n_vars:,}",
            f"- **Expression matrix:** `X` ({stored['dtype']}, max value {stored['max_value']:g}) — {stored['verdict']}.",
            f"- **Cell-type column:** `{cell_type_column or 'not auto-detected'}`",
            f"- **Treatment/group column:** `{group_column or 'not auto-detected'}`",
            "",
            "## Metadata",
            *metadata_sections,
            "",
            "## Conditions",
            *(condition_stats or ["- Could not build condition counts: need both a cell-type column and a drug-dose column."]),
            "",
            "## Most prevalent genes",
            "",
            "Genes present in the most cells. Prevalence is not the same as responding to a drug: this list is dominated by genes that are on everywhere, so use the variable-genes list below when picking genes for modeling.",
            "",
            top_genes.to_markdown(index=False, floatfmt=".3f"),
            "",
            "## Most variable genes",
            "",
            "Genes with the largest variance across cells. These are the genes whose levels actually differ between cells, so they are a better starting point than prevalence when picking genes that might respond to a drug.",
            "",
            top_variable.to_markdown(index=False, floatfmt=".3f"),
        ]
        if cell_type_counts is not None:
            report += ["", "## Cell-type counts", "", cell_type_counts.head(50).to_markdown(index=False)]
        if group_counts is not None:
            report += ["", f"## Counts by {group_column}", "", group_counts.head(50).to_markdown(index=False)]
        (args.output_dir / "report.md").write_text("\n".join(report) + "\n")
        print(f"Wrote summary to {args.output_dir}")
    finally:
        adata.file.close()


if __name__ == "__main__":
    main()
