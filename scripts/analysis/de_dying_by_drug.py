"""Differential expression: dying cells by drug.

Compares the dying-cell gene expression of a highly toxic drug
(Flavopiridol, 77% of its toxic-condition cells dying) against a less
toxic drug (YM155, 38% dying), to test whether the dying-cell
signature is a shared death state or drug-specific.

Primary comparison is within K562, the one line where both drugs have
a usable number of dying cells (Flavopiridol 15, YM155 23), each
against K562 vehicle. A pooled all-lines comparison is run as a
sensitivity check (Flavopiridol 55 vs YM155 82 dying cells), with the
caveat that the two drugs' dying cells have different line mixes.

Cell selection comes from the single-cell clustering assignments.
Kept cells are read from the normalized file; excluded (dying) cells
are read as raw counts from the raw file and normalized the same way
the pipeline did. Genes: the 12,965 post-filter genes. Per gene:
mean log expression, detection rate, log fold change, Wilcoxon
rank-sum with Benjamini-Hochberg FDR.

Usage (from the project root):
    .venv/bin/python scripts/de_dying_by_drug.py
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.h5io import decode_str_array, read_cat_col, read_csr_rows

import argparse

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assignments",
                   default="results/single_cell/toxic_clustering/"
                   "single_cell_assignments.csv")
    p.add_argument("--qc", default="results/qc/cell_qc.csv")
    p.add_argument("--norm", default="results/normalized/normalized.h5ad")
    p.add_argument("--raw", default="data/sciplex3.h5ad")
    p.add_argument("--averaged", default="results/averaged/averaged.h5ad")
    p.add_argument("--outdir", default="results/single_cell/de_by_drug")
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


def de_table(X, genes, mask_a, mask_b, label_a="a", label_b="b"):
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
    pvals = np.where(np.isnan(pvals), 1.0, pvals)
    df = pd.DataFrame({
        "gene": genes,
        f"mean_{label_a}": mean_a,
        f"mean_{label_b}": mean_b,
        "logfc": logfc,
        f"det_{label_a}": det_a,
        f"det_{label_b}": det_b,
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
    assert (sel["excluded"].to_numpy()
            == (assign["kept_excluded"] == "excluded").to_numpy()).all()
    assert (sel["cell_type"].to_numpy()
            == assign["cell_type"].to_numpy()).all()
    print("Assignment labels match the QC table")

    fn = h5py.File(args.norm, "r")
    norm_barcodes = decode_str_array(fn["obs/index/values"][:])
    kept_mask_all = ~qc["excluded"].to_numpy()
    qc_kept_barcodes = qc.loc[kept_mask_all, "cell_id"].to_numpy(
        dtype=object)
    assert len(norm_barcodes) == len(qc_kept_barcodes)
    assert (norm_barcodes == qc_kept_barcodes).all()
    print("Barcode check passed")

    norm_var = decode_str_array(fn["var/index/values"][:])
    norm_gene_to_col = {g: i for i, g in enumerate(norm_var)}
    fr = h5py.File(args.raw, "r")
    raw_var = decode_str_array(fr["var"]["index"][:])
    raw_gene_to_col = {g: i for i, g in enumerate(raw_var)}
    fa = h5py.File(args.averaged, "r")
    avg_genes = list(decode_str_array(fa["var/index/values"][:]))
    fa.close()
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

    # Masks. Dying = excluded cells of that drug. Vehicle control uses
    # kept vehicle cells only (8 vehicle cells are themselves excluded).
    prod = assign["product_name"].to_numpy(dtype=object)
    line = assign["cell_type"].to_numpy(dtype=object)
    group = assign["group"].to_numpy(dtype=object)
    excl = assign["kept_excluded"].to_numpy(dtype=object) == "excluded"
    kept = ~excl
    is_flav = prod == "Flavopiridol HCl"
    is_ym = prod == "YM155 (Sepantronium Bromide)"
    is_veh = group == "vehicle"
    flav_k562 = is_flav & (line == "K562") & excl
    ym_k562 = is_ym & (line == "K562") & excl
    veh_k562 = is_veh & (line == "K562") & kept
    flav_pool = is_flav & excl
    ym_pool = is_ym & excl
    veh_pool = is_veh & kept
    print(f"Flavopiridol K562 dying: {int(flav_k562.sum())}, "
          f"YM155 K562 dying: {int(ym_k562.sum())}, "
          f"K562 vehicle (kept): {int(veh_k562.sum())}")
    print(f"Flavopiridol pooled dying: {int(flav_pool.sum())}, "
          f"YM155 pooled dying: {int(ym_pool.sum())}, "
          f"vehicle (kept): {int(veh_pool.sum())}")

    # Pull expression for the union of the cells used.
    use = flav_k562 | ym_k562 | veh_k562 | flav_pool | ym_pool | veh_pool
    sub_assign = assign[use].reset_index(drop=True)
    sub_sel = sel[use].reset_index(drop=True)
    sub_qc_idx = sel_qc_idx[use]
    sub_is_kept = ~sub_sel["excluded"].to_numpy()
    kept_order = np.where(kept_mask_all)[0]
    kept_rank = {q: r for r, q in enumerate(kept_order)}
    norm_rows = np.array(
        [kept_rank[i] for i in sub_qc_idx[sub_is_kept]], dtype=np.int64)
    norm_rows_sorted = np.sort(norm_rows)
    X_kept = read_csr_rows(fn, norm_rows_sorted, norm_cols, group="X")
    fn.close()
    inv = np.argsort(norm_rows_sorted, kind="stable")
    order_back = np.empty(len(norm_rows), dtype=np.int64)
    order_back[inv] = np.arange(len(norm_rows))
    X_kept = X_kept[order_back]
    excl_rows = np.sort(sub_qc_idx[~sub_is_kept])
    X_excl_raw = read_csr_rows(fr, excl_rows, raw_cols, group="X")
    fr.close()
    X_excl_raw = X_excl_raw[:, raw_back]
    excl_totals = sub_sel.loc[~sub_is_kept, "total_counts"].to_numpy(
        dtype=np.float64)
    X_excl = np.log1p(X_excl_raw * 10000.0 / excl_totals[:, None])
    X = np.zeros((len(sub_assign), len(genes)), dtype=np.float64)
    X[sub_is_kept] = X_kept
    X[~sub_is_kept] = X_excl
    print(f"Expression matrix: {X.shape}")

    # Rebuild masks on the subset.
    s_prod = sub_assign["product_name"].to_numpy(dtype=object)
    s_line = sub_assign["cell_type"].to_numpy(dtype=object)
    s_group = sub_assign["group"].to_numpy(dtype=object)
    s_excl = sub_assign["kept_excluded"].to_numpy(dtype=object) == "excluded"
    s_kept = ~s_excl
    s_flav = s_prod == "Flavopiridol HCl"
    s_ym = s_prod == "YM155 (Sepantronium Bromide)"
    s_veh = s_group == "vehicle"
    m_flav_k562 = s_flav & (s_line == "K562") & s_excl
    m_ym_k562 = s_ym & (s_line == "K562") & s_excl
    m_veh_k562 = s_veh & (s_line == "K562") & s_kept
    m_flav_pool = s_flav & s_excl
    m_ym_pool = s_ym & s_excl
    m_veh_pool = s_veh & s_kept

    def run(mask_a, mask_b, name, la, lb):
        df = de_table(X, genes, mask_a, mask_b, la, lb)
        df = df.sort_values("logfc", ascending=False)
        df.to_csv(os.path.join(args.outdir, name), index=False)
        sig = df[df["fdr"] < 0.05]
        print(f"{name}: n={int(mask_a.sum())} vs {int(mask_b.sum())}, "
              f"{len(sig)} sig "
              f"({int((sig['logfc'] > 0).sum())} up, "
              f"{int((sig['logfc'] < 0).sum())} down), "
              f"median logfc {float(df['logfc'].median()):.3f}")
        return df

    df_fk = run(m_flav_k562, m_veh_k562,
                "de_flav_k562_vs_vehicle.csv", "flav", "veh")
    df_yk = run(m_ym_k562, m_veh_k562,
                "de_ym155_k562_vs_vehicle.csv", "ym155", "veh")
    df_direct = run(m_flav_k562, m_ym_k562,
                    "de_flav_vs_ym155_k562.csv", "flav", "ym155")
    df_fp = run(m_flav_pool, m_veh_pool,
                "de_flav_pooled_vs_vehicle.csv", "flav", "veh")
    df_yp = run(m_ym_pool, m_veh_pool,
                "de_ym155_pooled_vs_vehicle.csv", "ym155", "veh")

    # Compare the two K562 vs-vehicle profiles.
    m = df_fk.set_index("gene")[["logfc"]].join(
        df_yk.set_index("gene")[["logfc"]], lsuffix="_flav",
        rsuffix="_ym155")
    rho, p_rho = spearmanr(m["logfc_flav"], m["logfc_ym155"])
    print(f"\nK562 vs-vehicle logfc correlation (Spearman): "
          f"rho={rho:.3f}, p={p_rho:.2e}")
    sig_f = set(df_fk[(df_fk["fdr"] < 0.05)]["gene"])
    sig_y = set(df_yk[(df_yk["fdr"] < 0.05)]["gene"])
    print(f"Significant genes: Flav {len(sig_f)}, YM155 {len(sig_y)}, "
          f"overlap {len(sig_f & sig_y)}")
    sig_f_down = set(df_fk[(df_fk["fdr"] < 0.05)
                            & (df_fk["logfc"] < 0)]["gene"])
    sig_y_down = set(df_yk[(df_yk["fdr"] < 0.05)
                            & (df_yk["logfc"] < 0)]["gene"])
    print(f"Significant down: Flav {len(sig_f_down)}, "
          f"YM155 {len(sig_y_down)}, overlap {len(sig_f_down & sig_y_down)}")
    # Direct Flav vs YM155 dying comparison.
    sig_d = df_direct[df_direct["fdr"] < 0.05]
    print(f"Direct Flav vs YM155 dying (K562): {len(sig_d)} sig "
          f"({int((sig_d['logfc'] > 0).sum())} higher in Flav, "
          f"{int((sig_d['logfc'] < 0).sum())} higher in YM155)")

    # Scatter: Flav vs YM155 K562 logfc.
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(m["logfc_flav"], m["logfc_ym155"], s=4, alpha=0.4,
               c="#555555")
    lim = max(abs(m["logfc_flav"]).max(), abs(m["logfc_ym155"]).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="#052049", linestyle="--",
            linewidth=1)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("logfc, Flavopiridol dying vs K562 vehicle")
    ax.set_ylabel("logfc, YM155 dying vs K562 vehicle")
    ax.set_title(f"Dying-cell DE, K562: Flavopiridol vs YM155\n"
                 f"Spearman rho = {rho:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "flav_vs_ym155_k562_scatter.png"),
                dpi=150)
    plt.close(fig)
    print("Wrote", args.outdir)


if __name__ == "__main__":
    main()
