"""Cluster single cells from toxic conditions: do dying cells converge?

The averaged-condition clustering found that a drug's response looks
more like other drugs in the same line than like the same drug in
another line. This script tests the same question at single-cell
resolution, where the averages may hide the fatality, and tests the
convergence idea directly: as drugs push cells toward death, do the
dying cells converge on a common expression profile?

Cells come from three groups:
  toxic      all cells (kept and excluded) from conditions where more
             than 20% of cells sit above the mitochondrial threshold
  vehicle    subsampled untreated cells, same lines
  nontoxic   subsampled top-dose cells from conditions with a flag
             rate under 5%, the drug-treated-but-not-dying control

Kept cells are read from the normalized file. Excluded cells (above
the mitochondrial threshold) are not in the normalized file, so they
are read as raw counts from the raw file and normalized the same way
the pipeline did (total-count scale to 10,000 plus log1p, using each
cell's total counts from the QC table). The row mapping is verified
against barcodes before any values are read: the QC table's row order
must match the raw file, and the kept cells' barcodes in QC order
must match the normalized file's barcodes.

Features are the 188 non-mitochondrial genes from the mechanism
preselection. The 200-gene set contains 12 mitochondrial genes, and
those are dropped here: the excluded cells were defined by high
mitochondrial share, so including them would separate the groups by
construction. Mitochondrial fraction is kept as a label and an
overlay instead.

Usage (from the project root):
    .venv/bin/python scripts/cluster_single_cells.py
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

FLAG_RATE_TOXIC = 0.20
FLAG_RATE_NONTOXIC = 0.05
VEHICLE_PER_LINE = 300
NONTOXIC_PER_LINE = 200


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--norm", default="results/normalized/normalized.h5ad")
    p.add_argument("--raw", default="data/sciplex3.h5ad")
    p.add_argument("--qc", default="results/qc/cell_qc.csv")
    p.add_argument("--genes", default="results/mechanism/selected_genes.csv")
    p.add_argument("--averaged", default="results/averaged/averaged.h5ad")
    p.add_argument("--npc", type=int, default=20)
    p.add_argument("--outdir", default="results/single_cell/toxic_clustering")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(42)

    with open(args.genes, newline="") as fh:
        all_genes = [row["gene"] for row in csv.DictReader(fh)]
    mt_genes = [g for g in all_genes if g.startswith("MT-")]
    genes = [g for g in all_genes if not g.startswith("MT-")]
    print(f"Genes: {len(all_genes)} selected, {len(mt_genes)} mitochondrial "
          f"dropped, {len(genes)} used")

    qc = pd.read_csv(args.qc, usecols=[
        "cell_id", "cell_type", "product_name", "dose", "excluded",
        "mt_frac", "total_counts"])
    print(f"QC rows: {len(qc)}, excluded: {int(qc['excluded'].sum())}")

    # --- Select the toxic conditions ---
    cond = qc.groupby(["cell_type", "product_name", "dose"]).agg(
        n=("excluded", "size"), n_excl=("excluded", "sum"))
    cond["flag_rate"] = cond["n_excl"] / cond["n"]
    toxic_keys = set(
        cond[cond["flag_rate"] > FLAG_RATE_TOXIC].index.tolist())
    print(f"Toxic conditions (flag rate > {FLAG_RATE_TOXIC}): "
          f"{len(toxic_keys)}")
    for k in sorted(toxic_keys):
        row = cond.loc[k]
        print(f"  {k[0]} {k[1]} {int(k[2])}nM: n={int(row['n'])}, "
              f"excluded={int(row['n_excl'])}")

    key = list(zip(qc["cell_type"], qc["product_name"], qc["dose"]))
    is_toxic = np.array([k in toxic_keys for k in key])
    is_vehicle = (qc["product_name"] == "Vehicle").to_numpy()
    nontoxic_keys = set(
        cond[(cond["flag_rate"] < FLAG_RATE_NONTOXIC)
             & (cond.index.get_level_values("dose") == 10000)].index.tolist())

    sel_idx = []
    sel_group = []
    # Toxic: every cell, kept and excluded.
    for i in np.where(is_toxic)[0]:
        sel_idx.append(i)
        sel_group.append("toxic")
    # Vehicle: subsample per line.
    for line in sorted(set(qc["cell_type"])):
        pool = np.where(is_vehicle & (qc["cell_type"] == line))[0]
        take = rng.choice(pool, size=min(VEHICLE_PER_LINE, len(pool)),
                          replace=False)
        for i in sorted(take):
            sel_idx.append(i)
            sel_group.append("vehicle")
    # Non-toxic top dose: subsample per line.
    is_nontoxic = np.array([k in nontoxic_keys for k in key])
    for line in sorted(set(qc["cell_type"])):
        pool = np.where(is_nontoxic & (qc["cell_type"] == line))[0]
        take = rng.choice(pool, size=min(NONTOXIC_PER_LINE, len(pool)),
                          replace=False)
        for i in sorted(take):
            sel_idx.append(i)
            sel_group.append("nontoxic")
    # Pair each selected row with its group before sorting, so the
    # labels follow the indices.
    group_of = {}
    for i, g in zip(sel_idx, sel_group):
        group_of[i] = g
    sel_idx = np.array(sorted(sel_idx))
    sel_group = np.array([group_of[i] for i in sel_idx], dtype=object)
    sel = qc.iloc[sel_idx].reset_index(drop=True)
    print(f"Selected cells: {len(sel)} "
          f"(toxic {(sel_group == 'toxic').sum()}, "
          f"vehicle {(sel_group == 'vehicle').sum()}, "
          f"nontoxic {(sel_group == 'nontoxic').sum()})")
    print(f"  toxic kept: {int(((sel_group == 'toxic') & ~sel['excluded']).sum())}, "
          f"toxic excluded: {int(((sel_group == 'toxic') & sel['excluded']).sum())}")

    # --- Verify the row mapping against barcodes ---
    # (a) QC kept-cell barcodes, in order, must match the normalized
    # file's barcodes.
    fn = h5py.File(args.norm, "r")
    norm_barcodes = decode_str_array(fn["obs/index/values"][:])
    kept_mask = ~qc["excluded"].to_numpy()
    qc_kept_barcodes = qc.loc[kept_mask, "cell_id"].to_numpy(dtype=object)
    assert len(norm_barcodes) == len(qc_kept_barcodes), (
        f"normalized rows {len(norm_barcodes)} != kept cells "
        f"{len(qc_kept_barcodes)}")
    mismatch = np.where(norm_barcodes != qc_kept_barcodes)[0]
    assert len(mismatch) == 0, (
        f"barcode mismatch at {len(mismatch)} kept-cell positions, "
        f"first {mismatch[:5]}")
    print("Barcode check 1 passed: normalized barcodes match QC kept "
          "cells in order")
    # (b) Raw-file barcodes at sampled positions must match the QC table.
    fr = h5py.File(args.raw, "r")
    raw_index = fr["obs"]["index"]
    sample_pos = np.concatenate([
        np.arange(0, 200),
        np.arange(290000, 290200),
        np.arange(len(qc) - 200, len(qc)),
    ])
    raw_barcodes = decode_str_array(raw_index[sample_pos])
    qc_barcodes = qc["cell_id"].to_numpy(dtype=object)[sample_pos]
    assert np.array_equal(raw_barcodes, qc_barcodes), (
        "barcode mismatch between raw file and QC table")
    print("Barcode check 2 passed: raw barcodes match QC table at "
          f"{len(sample_pos)} sampled positions")

    # --- Gene columns in both files ---
    norm_var = decode_str_array(fn["var/index/values"][:])
    norm_gene_to_col = {g: i for i, g in enumerate(norm_var)}
    raw_var = decode_str_array(fr["var"]["index"][:])
    raw_gene_to_col = {g: i for i, g in enumerate(raw_var)}
    missing_norm = [g for g in genes if g not in norm_gene_to_col]
    missing_raw = [g for g in genes if g not in raw_gene_to_col]
    assert not missing_norm and not missing_raw, (
        f"genes missing: norm {missing_norm}, raw {missing_raw}")
    pairs = sorted((norm_gene_to_col[g], g) for g in genes)
    norm_cols = np.array([c for c, _ in pairs], dtype=np.int64)
    raw_pairs = sorted((raw_gene_to_col[g], g) for g in genes)
    raw_cols = np.array([c for c, _ in raw_pairs], dtype=np.int64)
    print("Gene columns mapped in both files")

    # --- Read values ---
    # Kept cells: normalized row = rank among kept cells in QC order.
    kept_order = np.where(kept_mask)[0]
    kept_rank = {qc_row: r for r, qc_row in enumerate(kept_order)}
    sel_is_kept = ~sel["excluded"].to_numpy()
    norm_rows = np.array(
        [kept_rank[i] for i in sel_idx[sel_is_kept]], dtype=np.int64)
    norm_rows_sorted = np.sort(norm_rows)
    X_kept = read_csr_rows(fn, norm_rows_sorted, norm_cols, group="X")
    fn.close()
    # Restore original order.
    inv = np.argsort(norm_rows_sorted, kind="stable")
    order_back = np.empty(len(norm_rows), dtype=np.int64)
    order_back[inv] = np.arange(len(norm_rows))
    X_kept = X_kept[order_back]

    # Excluded cells: raw counts at the QC row index, then the
    # pipeline normalization (total-count scale to 10,000 plus log1p).
    excl_rows = np.sort(sel_idx[~sel_is_kept])
    X_excl_raw = read_csr_rows(fr, excl_rows, raw_cols, group="X")
    fr.close()
    excl_totals = sel.loc[~sel_is_kept, "total_counts"].to_numpy(
        dtype=np.float64)
    # Reorder the excluded totals to match the sorted row order.
    excl_sel_pos = np.where(~sel_is_kept)[0]
    sort_back = np.argsort(sel_idx[~sel_is_kept], kind="stable")
    excl_totals_sorted = excl_totals[sort_back]
    X_excl = np.log1p(X_excl_raw * 10000.0 / excl_totals_sorted[:, None])
    # Restore original order.
    inv_e = np.argsort(excl_rows, kind="stable")
    order_back_e = np.empty(len(excl_rows), dtype=np.int64)
    order_back_e[inv_e] = np.arange(len(excl_rows))
    X_excl = X_excl[order_back_e]

    X = np.zeros((len(sel), len(genes)), dtype=np.float64)
    X[sel_is_kept] = X_kept
    X[~sel_is_kept] = X_excl
    print(f"Expression matrix: {X.shape}")

    # --- Sanity check: kept-cell means must match the averaged rows ---
    fa = h5py.File(args.averaged, "r")
    avg_cell_type = read_cat_col(fa, "cell_type")
    avg_product = read_cat_col(fa, "product_name")
    avg_dose = fa["obs/dose"][:]
    avg_var = decode_str_array(fa["var/index/values"][:])
    avg_gene_to_col = {g: i for i, g in enumerate(avg_var)}
    avg_pairs = sorted((avg_gene_to_col[g], g) for g in genes)
    avg_cols = np.array([c for c, _ in avg_pairs], dtype=np.int64)
    avg_key = {(c, p, float(d)): i for i, (c, p, d) in enumerate(
        zip(avg_cell_type, avg_product, avg_dose))}
    worst = 0.0
    for (line, drug, dose) in sorted(toxic_keys):
        m = ((sel["cell_type"] == line) & (sel["product_name"] == drug)
             & (sel["dose"] == dose) & sel_is_kept)
        if m.sum() == 0:
            continue
        kept_mean = X[m].mean(axis=0)
        ai = avg_key[(line, drug, float(dose))]
        avg_row = read_csr_rows(fa, np.array([ai]), avg_cols, group="X")[0]
        worst = max(worst, float(np.max(np.abs(kept_mean - avg_row))))
    fa.close()
    print(f"Averaged-row check: worst max abs diff over toxic conditions "
          f"= {worst:.2e}")
    assert worst < 1e-4, "kept-cell means do not match the averaged rows"

    # --- PCA + KMeans ---
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0.1, sd, 1.0)
    Z = (X - mu) / sd
    Zc = Z - Z.mean(axis=0)
    U, S, _ = np.linalg.svd(Zc, full_matrices=False)
    var_exp = (S ** 2) / (S ** 2).sum()
    PC = U[:, :args.npc] * S[:args.npc]
    print(f"PCs: first 2 explain {var_exp[0]:.1%}, {var_exp[1]:.1%}; "
          f"top {args.npc} explain {var_exp[:args.npc].sum():.1%}")

    labels = {
        "group": sel_group,
        "line": sel["cell_type"].to_numpy(dtype=object),
        "drug": sel["product_name"].to_numpy(dtype=object),
        "kept_excluded": np.where(sel["excluded"], "excluded", "kept"),
        "condition": np.array(
            [f"{c}|{p}|{int(d)}" for c, p, d in zip(
                sel["cell_type"], sel["product_name"], sel["dose"])],
            dtype=object),
    }
    clusters = {}
    for k in [4, 6, 10]:
        lab = KMeans(n_clusters=k, n_init=10,
                     random_state=42).fit_predict(PC)
        clusters[f"k{k}"] = lab
        print(f"k={k}:")
        for name, y in labels.items():
            print(f"  ARI vs {name}: {adjusted_rand_score(y, lab):.3f}")

    # Excluded cells only: do they split by drug or line, or stay together?
    excl_mask = sel["excluded"].to_numpy()
    print("Excluded cells only:")
    for k in [4, 6, 10]:
        lab = clusters[f"k{k}"][excl_mask]
        print(f"  k={k}: ARI vs drug "
              f"{adjusted_rand_score(labels['drug'][excl_mask], lab):.3f}, "
              f"vs line "
              f"{adjusted_rand_score(labels['line'][excl_mask], lab):.3f}")

    # --- Nearest-neighbour test for excluded cells ---
    sq = (PC ** 2).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * PC @ PC.T, 0))
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(axis=1)
    excl_idx = np.where(excl_mask)[0]
    nn_group = sel_group[nn[excl_idx]]
    nn_drug = labels["drug"][nn[excl_idx]]
    nn_line = labels["line"][nn[excl_idx]]
    own_drug = labels["drug"][excl_idx]
    own_line = labels["line"][excl_idx]
    nn_res = {
        "excluded, same drug": float(np.mean(
            (nn_group == "toxic") & (labels["kept_excluded"][nn[excl_idx]] == "excluded")
            & (nn_drug == own_drug))),
        "excluded, different drug, same line": float(np.mean(
            (nn_group == "toxic") & (labels["kept_excluded"][nn[excl_idx]] == "excluded")
            & (nn_drug != own_drug) & (nn_line == own_line))),
        "excluded, different drug, different line": float(np.mean(
            (nn_group == "toxic") & (labels["kept_excluded"][nn[excl_idx]] == "excluded")
            & (nn_drug != own_drug) & (nn_line != own_line))),
        "toxic kept, same condition": float(np.mean(
            (nn_group == "toxic") & (labels["kept_excluded"][nn[excl_idx]] == "kept")
            & (nn_drug == own_drug) & (nn_line == own_line))),
        "vehicle": float(np.mean(nn_group == "vehicle")),
        "nontoxic": float(np.mean(nn_group == "nontoxic")),
    }
    print("Excluded cells' nearest neighbour:")
    for k, v in nn_res.items():
        print(f"  {k}: {v:.3f}")

    # --- Toxicity score: projection onto excluded-minus-vehicle direction ---
    direction = (Z[excl_mask].mean(axis=0)
                 - Z[sel_group == "vehicle"].mean(axis=0))
    direction = direction / np.linalg.norm(direction)
    score = Z @ direction
    print("Toxicity score by group (median, q25-q75):")
    score_stats = {}
    for g in ["toxic", "vehicle", "nontoxic"]:
        s = score[sel_group == g]
        score_stats[g] = (float(np.median(s)), float(np.quantile(s, 0.25)),
                          float(np.quantile(s, 0.75)))
        print(f"  {g}: {score_stats[g][0]:.2f} "
              f"({score_stats[g][1]:.2f}-{score_stats[g][2]:.2f})")
    for status in ["kept", "excluded"]:
        m = (sel_group == "toxic") & (labels["kept_excluded"] == status)
        s = score[m]
        score_stats[f"toxic-{status}"] = (
            float(np.median(s)), float(np.quantile(s, 0.25)),
            float(np.quantile(s, 0.75)))
        print(f"  toxic-{status}: {score_stats[f'toxic-{status}'][0]:.2f} "
              f"({score_stats[f'toxic-{status}'][1]:.2f}-"
              f"{score_stats[f'toxic-{status}'][2]:.2f})")

    # --- Condition means: kept vs all vs excluded (convergence check) ---
    print("Condition-mean distances (188-gene log space):")
    mean_rows = []
    for (line, drug, dose) in sorted(toxic_keys):
        m = ((sel["cell_type"] == line) & (sel["product_name"] == drug)
             & (sel["dose"] == dose))
        if m.sum() == 0:
            continue
        kept_m = X[m & sel_is_kept].mean(axis=0)
        excl_m = (X[m & ~sel_is_kept].mean(axis=0)
                  if (~sel_is_kept & m).sum() > 0 else None)
        all_m = X[m].mean(axis=0)
        d_kept_all = float(np.linalg.norm(kept_m - all_m))
        d_kept_excl = (float(np.linalg.norm(kept_m - excl_m))
                       if excl_m is not None else float("nan"))
        mean_rows.append((line, drug, int(dose), int(m.sum()),
                          int((m & ~sel_is_kept).sum()), d_kept_all,
                          d_kept_excl, excl_m))
        print(f"  {line} {drug} {int(dose)}nM: n={int(m.sum())} "
              f"excl={int((m & ~sel_is_kept).sum())} "
              f"|kept-all|={d_kept_all:.2f} |kept-excl|={d_kept_excl:.2f}")
    # Mean pairwise distance between excluded-means vs between kept-means.
    excl_means = np.array([r[7] for r in mean_rows if r[7] is not None])
    kept_means = []
    for (line, drug, dose) in sorted(toxic_keys):
        m = ((sel["cell_type"] == line) & (sel["product_name"] == drug)
             & (sel["dose"] == dose) & sel_is_kept)
        if m.sum() > 0:
            kept_means.append(X[m].mean(axis=0))
    kept_means = np.array(kept_means)

    def mean_pairwise(A):
        d = []
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                d.append(np.linalg.norm(A[i] - A[j]))
        return float(np.mean(d)) if d else float("nan")

    print(f"Mean pairwise distance between excluded-cell means: "
          f"{mean_pairwise(excl_means):.2f}")
    print(f"Mean pairwise distance between kept-cell means: "
          f"{mean_pairwise(kept_means):.2f}")

    # --- Write outputs ---
    with open(os.path.join(args.outdir, "single_cell_assignments.csv"),
              "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_id", "cell_type", "product_name", "dose", "group",
                    "kept_excluded", "mt_frac", "total_counts",
                    "cluster_k4", "cluster_k6", "cluster_k10",
                    "pc1", "pc2", "toxicity_score"])
        for i in range(len(sel)):
            w.writerow([
                sel["cell_id"].iloc[i], sel["cell_type"].iloc[i],
                sel["product_name"].iloc[i], int(sel["dose"].iloc[i]),
                sel_group[i], labels["kept_excluded"][i],
                f"{sel['mt_frac'].iloc[i]:.4f}",
                int(sel["total_counts"].iloc[i]),
                int(clusters["k4"][i]), int(clusters["k6"][i]),
                int(clusters["k10"][i]),
                f"{PC[i, 0]:.3f}", f"{PC[i, 1]:.3f}",
                f"{score[i]:.3f}",
            ])

    lines = [
        "# Single-cell clustering: toxic conditions",
        "",
        f"Cells: {len(sel)} (toxic {int((sel_group == 'toxic').sum())}, "
        f"vehicle {int((sel_group == 'vehicle').sum())}, "
        f"nontoxic {int((sel_group == 'nontoxic').sum())}); "
        f"genes: {len(genes)} (200 preselected minus 12 mitochondrial)",
        f"Toxic conditions: {len(toxic_keys)} (flag rate > "
        f"{FLAG_RATE_TOXIC}); toxic excluded cells: "
        f"{int(((sel_group == 'toxic') & sel['excluded']).sum())}",
        f"PCs: top {args.npc} explain {var_exp[:args.npc].sum():.1%} "
        f"(PC1 {var_exp[0]:.1%}, PC2 {var_exp[1]:.1%})",
        f"Averaged-row check: worst max abs diff {worst:.2e}",
        "",
        "## Cluster agreement with known labels (adjusted Rand index)",
        "",
        "| clustering | group | line | drug | kept/excluded | condition |",
        "|---|---|---|---|---|---|",
    ]
    for k in [4, 6, 10]:
        lab = clusters[f"k{k}"]
        lines.append(
            f"| k={k} | {adjusted_rand_score(labels['group'], lab):.3f} | "
            f"{adjusted_rand_score(labels['line'], lab):.3f} | "
            f"{adjusted_rand_score(labels['drug'], lab):.3f} | "
            f"{adjusted_rand_score(labels['kept_excluded'], lab):.3f} | "
            f"{adjusted_rand_score(labels['condition'], lab):.3f} |"
        )
    lines += [
        "",
        "## Excluded cells only: cluster agreement",
        "",
        "| clustering | vs drug | vs line |",
        "|---|---|---|",
    ]
    for k in [4, 6, 10]:
        lab = clusters[f"k{k}"][excl_mask]
        lines.append(
            f"| k={k} | "
            f"{adjusted_rand_score(labels['drug'][excl_mask], lab):.3f} | "
            f"{adjusted_rand_score(labels['line'][excl_mask], lab):.3f} |"
        )
    lines += [
        "",
        "## Excluded cells' nearest neighbour",
        "",
        "| neighbour is... | fraction |",
        "|---|---|",
    ]
    for k, v in nn_res.items():
        lines.append(f"| {k} | {v:.3f} |")
    lines += [
        "",
        "## Toxicity score by group (median, q25-q75)",
        "",
        "| group | median | q25 | q75 |",
        "|---|---|---|---|",
    ]
    for g, (med, q25, q75) in score_stats.items():
        lines.append(f"| {g} | {med:.2f} | {q25:.2f} | {q75:.2f} |")
    lines += [
        "",
        "## Condition means (kept vs all vs excluded)",
        "",
        f"Mean pairwise distance between excluded-cell means: "
        f"{mean_pairwise(excl_means):.2f}",
        f"Mean pairwise distance between kept-cell means: "
        f"{mean_pairwise(kept_means):.2f}",
        "",
        "| line | drug | dose | n | excluded | |kept-all| | |kept-excl| |",
        "|---|---|---|---|---|---|---|",
    ]
    for (line, drug, dose, n, n_ex, d_ka, d_ke, _) in mean_rows:
        lines.append(
            f"| {line} | {drug} | {dose} | {n} | {n_ex} | {d_ka:.2f} | "
            f"{d_ke:.2f} |"
        )
    with open(os.path.join(args.outdir, "single_cell_summary.md"),
              "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # --- Figures ---
    line_colors = {"A549": "#2e86c1", "K562": "#27ae60", "MCF7": "#8e44ad"}
    group_colors = {"toxic": "#c0392b", "vehicle": "#888888",
                    "nontoxic": "#2e86c1"}

    def scatter(ax, X2, color_by, title, colors=None, cmap=None):
        vals = np.array(color_by)
        if cmap is not None:
            sc = ax.scatter(X2[:, 0], X2[:, 1], s=10, alpha=0.6,
                            c=vals, cmap=cmap)
            plt.colorbar(sc, ax=ax, label="mitochondrial fraction")
        else:
            for val in sorted(set(vals), key=str):
                m = vals == val
                c = colors.get(val) if colors else None
                ax.scatter(X2[m, 0], X2[m, 1], s=10, alpha=0.6, c=c,
                           label=val)
            ax.legend(markerscale=2, fontsize=8, loc="best")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(title)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, PC[:, :2], sel_group, "Single cells, coloured by group",
            colors=group_colors)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_group.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, PC[:, :2], labels["line"],
            "Single cells, coloured by cell line", colors=line_colors)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_line.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, PC[:, :2], sel["mt_frac"].to_numpy(),
            "Single cells, coloured by mitochondrial fraction",
            cmap="viridis")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_mtfrac.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, PC[:, :2], clusters["k6"],
            "Single cells, coloured by KMeans cluster (k=6)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_cluster.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, PC[:, :2], labels["kept_excluded"],
            "Single cells, coloured by kept vs excluded",
            colors={"kept": "#2e86c1", "excluded": "#c0392b"})
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_kept_excluded.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for g in ["vehicle", "nontoxic", "toxic"]:
        s = score[sel_group == g]
        ax.hist(s, bins=40, alpha=0.55, label=g, density=True)
    ax.set_xlabel("Toxicity score (projection onto excluded-minus-vehicle)")
    ax.set_ylabel("Density")
    ax.set_title("Toxicity score by group")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "toxicity_score_hist.png"),
                dpi=150)
    plt.close(fig)

    print("Wrote", args.outdir)


if __name__ == "__main__":
    main()
