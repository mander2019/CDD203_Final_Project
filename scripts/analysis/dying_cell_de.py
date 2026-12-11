"""Differential expression: dying cells vs controls, single-cell level.

The dying cells are the excluded cells from the toxic conditions
(above the mitochondrial threshold). The primary control is vehicle
(untreated). Two secondary controls separate dying from merely
drug-treated: the survivors of the same toxic conditions
(toxic-kept) and top-dose cells from non-toxic conditions.

The cell list comes from the single-cell clustering assignments, so
the selection is identical to that analysis. Kept cells are read from
the normalized file; excluded cells are read as raw counts from the
raw file and normalized the same way the pipeline did. The row
mapping is verified against barcodes first.

Genes: the 12,965 post-filter genes (the project's analysis gene
set), not all 58,347, so the multiple-testing burden covers genes
that are actually expressed. Per gene and per comparison: mean log
expression, detection rate (fraction of cells with expression > 0),
log fold change, Wilcoxon rank-sum test with Benjamini-Hochberg
FDR. Genes with no variance in either group get p = 1. A per-line
breakdown guards against line imbalance: dying cells are 55% A549,
24% K562, 21% MCF7, while vehicle is balanced, so a gene is flagged
as a consistent dying marker only when its log fold change has the
same sign in all three lines.

Usage (from the project root):
    .venv/bin/python scripts/dying_cell_de.py
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.h5io import decode_str_array, read_cat_col, read_csr_rows

import argparse
import csv

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assignments",
                   default="results/single_cell/toxic_clustering/"
                   "single_cell_assignments.csv")
    p.add_argument("--qc", default="results/qc/cell_qc.csv")
    p.add_argument("--norm", default="results/normalized/normalized.h5ad")
    p.add_argument("--raw", default="data/sciplex3.h5ad")
    p.add_argument("--averaged", default="results/averaged/averaged.h5ad")
    p.add_argument("--outdir", default="results/single_cell/dying_de")
    return p.parse_args()


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR, same order as input."""
    p = np.nan_to_num(np.asarray(pvals, dtype=np.float64), nan=1.0)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    fdr = np.empty(m, dtype=np.float64)
    fdr[order] = np.minimum(ranked, 1.0)
    return fdr


def de_table(X, genes, mask_a, mask_b):
    """Per-gene DE between two cell masks. Returns a DataFrame."""
    A = X[mask_a]
    B = X[mask_b]
    mean_a = A.mean(axis=0)
    mean_b = B.mean(axis=0)
    det_a = (A > 0).mean(axis=0)
    det_b = (B > 0).mean(axis=0)
    logfc = mean_a - mean_b
    pvals = np.empty(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        _, p = mannwhitneyu(A[:, j], B[:, j], alternative="two-sided")
        pvals[j] = p
    # Genes with no variance in either group get an undefined test;
    # that is no evidence of a difference.
    pvals = np.where(np.isnan(pvals), 1.0, pvals)
    df = pd.DataFrame({
        "gene": genes,
        "mean_dying": mean_a,
        "mean_control": mean_b,
        "logfc": logfc,
        "det_dying": det_a,
        "det_control": det_b,
        "det_diff": det_a - det_b,
        "p": pvals,
        "fdr": bh_fdr(pvals),
    })
    return df


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    assign = pd.read_csv(args.assignments)
    print(f"Assignments: {len(assign)} cells")
    qc = pd.read_csv(args.qc, usecols=[
        "cell_id", "cell_type", "product_name", "dose", "excluded",
        "mt_frac", "total_counts"])
    qc_row = {cid: i for i, cid in enumerate(qc["cell_id"])}
    sel_qc_idx = np.array([qc_row[c] for c in assign["cell_id"]],
                          dtype=np.int64)
    sel = qc.iloc[sel_qc_idx].reset_index(drop=True)
    # Cross-check the assignment labels against the QC table.
    assert (sel["excluded"].to_numpy()
            == (assign["kept_excluded"] == "excluded").to_numpy()).all()
    assert (sel["cell_type"].to_numpy()
            == assign["cell_type"].to_numpy()).all()
    print("Assignment labels match the QC table")

    # Barcode verification: normalized barcodes must match QC kept cells.
    fn = h5py.File(args.norm, "r")
    norm_barcodes = decode_str_array(fn["obs/index/values"][:])
    kept_mask_all = ~qc["excluded"].to_numpy()
    qc_kept_barcodes = qc.loc[kept_mask_all, "cell_id"].to_numpy(
        dtype=object)
    assert len(norm_barcodes) == len(qc_kept_barcodes)
    assert (norm_barcodes == qc_kept_barcodes).all()
    print("Barcode check passed: normalized barcodes match QC kept cells")

    norm_var = decode_str_array(fn["var/index/values"][:])
    norm_gene_to_col = {g: i for i, g in enumerate(norm_var)}
    fr = h5py.File(args.raw, "r")
    raw_var = decode_str_array(fr["var"]["index"][:])
    raw_gene_to_col = {g: i for i, g in enumerate(raw_var)}
    # The analysis gene set: the 12,965 post-filter genes from the
    # averaged file. Order them by normalized column. The raw file's
    # columns are read in sorted raw order and permuted back, so the
    # two files' columns line up by gene name even if their var
    # orders differ.
    fa = h5py.File(args.averaged, "r")
    avg_genes = list(decode_str_array(fa["var/index/values"][:]))
    fa.close()
    missing_norm = [g for g in avg_genes if g not in norm_gene_to_col]
    missing_raw = [g for g in avg_genes if g not in raw_gene_to_col]
    assert not missing_norm and not missing_raw, (
        f"genes missing: norm {len(missing_norm)}, "
        f"raw {len(missing_raw)}")
    order = sorted((norm_gene_to_col[g], g) for g in avg_genes)
    genes = [g for _, g in order]
    norm_cols = np.array([c for c, _ in order], dtype=np.int64)
    raw_cols_unsorted = np.array(
        [raw_gene_to_col[g] for g in genes], dtype=np.int64)
    raw_sort = np.argsort(raw_cols_unsorted, kind="stable")
    raw_cols = raw_cols_unsorted[raw_sort]
    raw_back = np.empty(len(genes), dtype=np.int64)
    raw_back[raw_sort] = np.arange(len(genes))
    print(f"Genes: {len(genes)}")

    # Pull expression for the selected cells.
    sel_is_kept = ~sel["excluded"].to_numpy()
    kept_order = np.where(kept_mask_all)[0]
    kept_rank = {qc_row: r for r, qc_row in enumerate(kept_order)}
    norm_rows = np.array(
        [kept_rank[i] for i in sel_qc_idx[sel_is_kept]], dtype=np.int64)
    norm_rows_sorted = np.sort(norm_rows)
    X_kept = read_csr_rows(fn, norm_rows_sorted, norm_cols, group="X")
    fn.close()
    inv = np.argsort(norm_rows_sorted, kind="stable")
    order_back = np.empty(len(norm_rows), dtype=np.int64)
    order_back[inv] = np.arange(len(norm_rows))
    X_kept = X_kept[order_back]

    excl_rows = np.sort(sel_qc_idx[~sel_is_kept])
    X_excl_raw = read_csr_rows(fr, excl_rows, raw_cols, group="X")
    fr.close()
    # Reorder the raw columns back into the `genes` order.
    X_excl_raw = X_excl_raw[:, raw_back]
    excl_totals = sel.loc[~sel_is_kept, "total_counts"].to_numpy(
        dtype=np.float64)
    # sel_qc_idx[~sel_is_kept] is already sorted, so totals align.
    X_excl = np.log1p(X_excl_raw * 10000.0 / excl_totals[:, None])

    X = np.zeros((len(sel), len(genes)), dtype=np.float64)
    X[sel_is_kept] = X_kept
    X[~sel_is_kept] = X_excl
    print(f"Expression matrix: {X.shape}")

    group = assign["group"].to_numpy(dtype=object)
    kept_excl = assign["kept_excluded"].to_numpy(dtype=object)
    line = assign["cell_type"].to_numpy(dtype=object)
    dying = (group == "toxic") & (kept_excl == "excluded")
    vehicle = group == "vehicle"
    toxic_kept = (group == "toxic") & (kept_excl == "kept")
    nontoxic = group == "nontoxic"
    print(f"dying {int(dying.sum())}, vehicle {int(vehicle.sum())}, "
          f"toxic-kept {int(toxic_kept.sum())}, "
          f"nontoxic {int(nontoxic.sum())}")

    # Primary comparison: dying vs vehicle, plus per-line logFC.
    df = de_table(X, genes, dying, vehicle)
    for ln in ["A549", "K562", "MCF7"]:
        m_d = dying & (line == ln)
        m_v = vehicle & (line == ln)
        df[f"logfc_{ln}"] = X[m_d].mean(axis=0) - X[m_v].mean(axis=0)
    df["consistent"] = (
        (np.sign(df["logfc_A549"]) == np.sign(df["logfc"]))
        & (np.sign(df["logfc_K562"]) == np.sign(df["logfc"]))
        & (np.sign(df["logfc_MCF7"]) == np.sign(df["logfc"]))
        & (df["logfc"] != 0))
    df = df.sort_values("logfc", ascending=False)
    df.to_csv(os.path.join(args.outdir, "de_dying_vs_vehicle.csv"),
              index=False)

    # Secondary comparisons (pooled only).
    df_k = de_table(X, genes, dying, toxic_kept)
    df_k = df_k.sort_values("logfc", ascending=False)
    df_k.to_csv(os.path.join(args.outdir, "de_dying_vs_toxickept.csv"),
                index=False)
    df_n = de_table(X, genes, dying, nontoxic)
    df_n = df_n.sort_values("logfc", ascending=False)
    df_n.to_csv(os.path.join(args.outdir, "de_dying_vs_nontoxic.csv"),
                index=False)

    sig = df[df["fdr"] < 0.05]
    print(f"Dying vs vehicle: {len(sig)} genes FDR < 0.05 "
          f"({int((sig['logfc'] > 0).sum())} up, "
          f"{int((sig['logfc'] < 0).sum())} down)")
    print(f"  consistent across all three lines: "
          f"{int((sig['consistent']).sum())}")
    # Mitochondrial genes top the up list by construction (the dying
    # cells were defined by high mitochondrial share), so the main
    # tables exclude them; they are reported separately.
    is_mt = df["gene"].str.startswith("MT-")
    mt_sig = sig[is_mt]
    print(f"  mitochondrial genes significant: {len(mt_sig)}, logfc "
          f"{mt_sig['logfc'].min():.2f} to {mt_sig['logfc'].max():.2f}"
          if len(mt_sig) else "  no mitochondrial genes significant")
    top_up = sig[(sig["logfc"] > 0) & (~is_mt)].head(20)
    top_down = sig[(sig["logfc"] < 0) & (~is_mt)].tail(20).iloc[::-1]
    print("Top up-regulated (dying vs vehicle):")
    for _, r in top_up.iterrows():
        print(f"  {r['gene']}: logfc {r['logfc']:.2f}, det "
              f"{r['det_dying']:.2f} vs {r['det_control']:.2f}, "
              f"fdr {r['fdr']:.2e}, per-line "
              f"{r['logfc_A549']:.2f}/{r['logfc_K562']:.2f}/"
              f"{r['logfc_MCF7']:.2f}")
    print("Top down-regulated (dying vs vehicle):")
    for _, r in top_down.iterrows():
        print(f"  {r['gene']}: logfc {r['logfc']:.2f}, det "
              f"{r['det_dying']:.2f} vs {r['det_control']:.2f}, "
              f"fdr {r['fdr']:.2e}, per-line "
              f"{r['logfc_A549']:.2f}/{r['logfc_K562']:.2f}/"
              f"{r['logfc_MCF7']:.2f}")

    # Summary markdown.
    def table_rows(frame):
        out = []
        for _, r in frame.iterrows():
            out.append(
                f"| {r['gene']} | {r['logfc']:.2f} | "
                f"{r['mean_dying']:.2f} | {r['mean_control']:.2f} | "
                f"{r['det_dying']:.2f} | {r['det_control']:.2f} | "
                f"{r['logfc_A549']:.2f} | {r['logfc_K562']:.2f} | "
                f"{r['logfc_MCF7']:.2f} | "
                f"{'yes' if r['consistent'] else 'no'} | {r['fdr']:.1e} |")
        return out

    lines = [
        "# Dying cells vs vehicle: differential expression",
        "",
        f"Cells: dying {int(dying.sum())}, vehicle {int(vehicle.sum())}, "
        f"toxic-kept {int(toxic_kept.sum())}, "
        f"nontoxic {int(nontoxic.sum())}; genes: {len(genes)}",
        f"Significant (FDR < 0.05): {len(sig)} "
        f"({int((sig['logfc'] > 0).sum())} up, "
        f"{int((sig['logfc'] < 0).sum())} down); consistent across all "
        f"three lines: {int(sig['consistent'].sum())}",
        f"Mitochondrial genes significant: {len(mt_sig)} "
        f"(expected: the dying cells were defined by high "
        f"mitochondrial share; they are excluded from the tables below)",
        "",
        "logfc is the difference of mean log-normalized expression "
        "(dying minus vehicle). det is the fraction of cells with "
        "expression > 0. consistent means the per-line log fold change "
        "has the same sign in A549, K562 and MCF7.",
        "",
        "## Top up-regulated in dying cells",
        "",
        "| gene | logfc | mean dying | mean vehicle | det dying | "
        "det vehicle | logfc A549 | logfc K562 | logfc MCF7 | "
        "consistent | FDR |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += table_rows(top_up)
    lines += [
        "",
        "## Top down-regulated in dying cells",
        "",
        "| gene | logfc | mean dying | mean vehicle | det dying | "
        "det vehicle | logfc A549 | logfc K562 | logfc MCF7 | "
        "consistent | FDR |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += table_rows(top_down)
    with open(os.path.join(args.outdir, "de_summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # Volcano plot: dying vs vehicle.
    fig, ax = plt.subplots(figsize=(8, 6))
    x = df["logfc"].to_numpy()
    y = -np.log10(df["fdr"].to_numpy())
    ax.scatter(x, y, s=6, alpha=0.5, c="#888888")
    sig_up = df[(df["fdr"] < 0.05) & (df["logfc"] > 1)]
    sig_down = df[(df["fdr"] < 0.05) & (df["logfc"] < -1)]
    ax.scatter(sig_up["logfc"], -np.log10(sig_up["fdr"]), s=12,
               c="#c0392b", label="up, FDR<0.05, logfc>1")
    ax.scatter(sig_down["logfc"], -np.log10(sig_down["fdr"]), s=12,
               c="#2e86c1", label="down, FDR<0.05, logfc<-1")
    for _, r in pd.concat([top_up.head(8), top_down.head(8)]).iterrows():
        ax.annotate(r["gene"], (r["logfc"], -np.log10(r["fdr"])),
                    fontsize=8)
    ax.axhline(-np.log10(0.05), color="#888888", linestyle="--",
               linewidth=0.8)
    ax.set_xlabel("log fold change (dying minus vehicle)")
    ax.set_ylabel("-log10 FDR")
    ax.set_title("Dying cells vs vehicle")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "volcano_dying_vs_vehicle.png"),
                dpi=150)
    plt.close(fig)

    # Dot plot: top genes, mean expression per group.
    top_genes = list(top_up["gene"].head(12)) + list(
        top_down["gene"].head(12))
    gidx = {g: i for i, g in enumerate(genes)}
    groups = [("dying", dying), ("toxic-kept", toxic_kept),
              ("vehicle", vehicle), ("nontoxic", nontoxic)]
    means = np.zeros((len(top_genes), len(groups)))
    dets = np.zeros((len(top_genes), len(groups)))
    for gi, g in enumerate(top_genes):
        col = X[:, gidx[g]]
        for k, (_, m) in enumerate(groups):
            means[gi, k] = col[m].mean()
            dets[gi, k] = (col[m] > 0).mean()
    fig, ax = plt.subplots(figsize=(8, 7))
    ypos = np.arange(len(top_genes))
    xpos = np.arange(len(groups))
    for gi in range(len(top_genes)):
        for k in range(len(groups)):
            ax.scatter(xpos[k], ypos[gi],
                       s=40 + 360 * dets[gi, k],
                       c=[means[gi, k]], cmap="RdBu_r",
                       vmin=-0.5, vmax=2.5, edgecolors="white",
                       linewidths=0.5)
    ax.set_xticks(xpos)
    ax.set_xticklabels([g for g, _ in groups])
    ax.set_yticks(ypos)
    ax.set_yticklabels(top_genes)
    ax.invert_yaxis()
    ax.set_title("Top DE genes: mean expression (colour) and detection "
                 "rate (size)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "top_genes_dotplot.png"), dpi=150)
    plt.close(fig)

    print("Wrote", args.outdir)


if __name__ == "__main__":
    main()
