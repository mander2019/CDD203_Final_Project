"""First look at single cells: HDAC inhibitor in MCF7 vs vehicle.

Reads the normalized file with h5py only, pulling just what this look
needs: the few obs columns that define the conditions, and the CSR
values for those rows in the 200 response genes. No anndata, no
sklearn, no averaged file, no full-matrix reads.

Usage (from the project root):
    .venv/bin/python scripts/analysis/dacinostat/explore_single_cell.py
    .venv/bin/python scripts/analysis/dacinostat/explore_single_cell.py --drug "Trichostatin A (TSA)"
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from common.h5io import decode_str_array, read_cat_col, read_csr_rows

import argparse
import csv

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="results/normalized/normalized.h5ad")
    p.add_argument("--genes", default="results/mechanism/selected_genes.csv")
    p.add_argument("--master", default="results/h5ad_summary/drug_master_list.csv")
    p.add_argument("--drug", default=None,
                   help="product_name; default picks the strongest HDAC drug")
    p.add_argument("--cell-type", default="MCF7")
    p.add_argument("--outdir", default="results/single_cell/dacinostat")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    line = args.cell_type

    with open(args.genes, newline="") as fh:
        genes = [row["gene"] for row in csv.DictReader(fh)]
    hdac = []
    with open(args.master, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["target"] == "HDAC":
                hdac.append(row["product_name"])

    f = h5py.File(args.data, "r")
    # Gene symbols live in the var index, stored as a string group
    # (mask + values) in this anndata version.
    var_index = decode_str_array(f["var/index/values"][:])
    gene_to_col = {g: i for i, g in enumerate(var_index)}
    pairs = sorted((gene_to_col[g], g) for g in genes)
    gene_cols = np.array([c for c, _ in pairs], dtype=np.int64)
    gene_names = [g for _, g in pairs]

    # Only the obs columns that define the conditions. The codes are
    # small; the numeric columns are read whole because they are what
    # the row search runs on (~7 MB total, not the full obs table).
    cell_type = read_cat_col(f, "cell_type")
    product = read_cat_col(f, "product_name")
    dose = f["obs/dose"][:]
    is_veh = f["obs/is_vehicle"][:]
    print("Cells in file:", len(cell_type))

    veh_idx = np.where((cell_type == line) & (is_veh == True))[0]
    print(f"  {line} vehicle: {len(veh_idx)} cells")

    # --- Rank the HDAC drugs by effect size, top dose only ---
    rank_idx = {"vehicle": veh_idx}
    for drug in hdac:
        idx = np.where(
            (cell_type == line) & (product == drug) & (dose == 10000)
        )[0]
        if len(idx):
            rank_idx[drug] = idx
    rank_labels = np.concatenate(
        [np.full(len(v), k) for k, v in rank_idx.items()]
    )
    rank_rows = np.concatenate(list(rank_idx.values()))
    srt = np.argsort(rank_rows)
    rank_rows = rank_rows[srt]
    rank_labels = rank_labels[srt]
    X_rank = read_csr_rows(f, rank_rows, gene_cols)
    print(f"  ranking pass: {len(rank_rows)} cells read")

    veh_mean = X_rank[rank_labels == "vehicle"].mean(axis=0)
    ranked = []
    for drug in hdac:
        m = rank_labels == drug
        if m.sum() == 0:
            continue
        d = X_rank[m].mean(axis=0) - veh_mean
        ranked.append((float(np.linalg.norm(d)), drug))
    ranked.sort(reverse=True)
    print("Top HDAC drugs in", line, "at 10uM by response size:")
    for m, n in ranked[:5]:
        print(f"  {n}: {m:.2f}")
    drug = args.drug or ranked[0][1]
    print("Drug for this look:", drug)
    effect_size = float(ranked[0][0]) if drug == ranked[0][1] else None

    # --- Pull the winner at every dose (top dose already in memory) ---
    groups = {"vehicle": veh_idx}
    top_idx = rank_idx[drug]
    groups["10000nM"] = top_idx
    low = {}
    for d in [10, 100, 1000]:
        idx = np.where(
            (cell_type == line) & (product == drug) & (dose == d)
        )[0]
        low[f"{d}nM"] = idx
        groups[f"{d}nM"] = idx
    for k, v in groups.items():
        print(f"  {k}: {len(v)} cells")

    # Assemble the analysis set: vehicle + winner at 4 doses.
    labels = np.concatenate(
        [np.full(len(v), k) for k, v in groups.items()]
    )
    all_rows = np.concatenate(list(groups.values()))
    srt = np.argsort(all_rows)
    all_rows = all_rows[srt]
    labels = labels[srt]
    # Reuse the top-dose rows already read in the ranking pass.
    X = np.zeros((len(all_rows), len(gene_cols)), dtype=np.float64)
    top_mask_rank = rank_labels == drug
    top_rows_rank = rank_rows[top_mask_rank]
    top_X = X_rank[top_mask_rank]
    # Map ranking-pass top rows into the analysis set.
    pos_in_all = {r: i for i, r in enumerate(all_rows)}
    for j, r in enumerate(top_rows_rank):
        X[pos_in_all[int(r)]] = top_X[j]
    veh_mask_rank = rank_labels == "vehicle"
    veh_rows_rank = rank_rows[veh_mask_rank]
    veh_X = X_rank[veh_mask_rank]
    for j, r in enumerate(veh_rows_rank):
        X[pos_in_all[int(r)]] = veh_X[j]
    # Read the lower doses (the only rows not already in memory).
    low_rows = np.concatenate(list(low.values()))
    if len(low_rows):
        srt_low = np.argsort(low_rows)
        low_rows_s = low_rows[srt_low]
        X_low = read_csr_rows(f, low_rows_s, gene_cols)
        for j, r in enumerate(low_rows_s):
            X[pos_in_all[int(r)]] = X_low[j]
    print(f"  analysis set: {len(all_rows)} cells, "
          f"{len(low_rows)} read fresh")

    # Replicate and cycle phase for just these rows (fancy-indexed reads).
    rep = decode_str_array(f["obs/replicate/categories"][:])[
        f["obs/replicate/codes"][all_rows]
    ]
    g1s = f["obs/g1s_score"][all_rows]
    g2m = f["obs/g2m_score"][all_rows]
    f.close()

    # --- Scores: projection onto the drug-vs-vehicle direction ---
    veh = labels == "vehicle"
    top = labels == "10000nM"
    drug_mean = X[top].mean(axis=0)
    d = drug_mean - veh_mean
    if effect_size is None:
        effect_size = float(np.linalg.norm(d))
    d_norm = d / np.linalg.norm(d)
    score = (X - veh_mean) @ d_norm
    dist = np.linalg.norm(X - veh_mean, axis=1)
    print(f"Mean effect size: {effect_size:.2f}")

    q95 = float(np.quantile(score[veh], 0.95))
    q99 = float(np.quantile(score[veh], 0.99))
    print(f"Vehicle score quantiles: q95={q95:.2f} q99={q99:.2f}")

    # --- Text summary ---
    lines = [
        "# Single-cell look: HDAC in MCF7",
        "",
        f"Drug: {drug} (strongest HDAC response in MCF7 at 10uM, "
        f"response size {ranked[0][0]:.2f})",
        f"Cell line: {line}; genes used: {len(genes)} (mechanism preselection)",
        f"Mean effect size: {effect_size:.2f} log units along the drug direction",
        f"Vehicle score q95={q95:.2f}, q99={q99:.2f}",
        "",
        "## Cells per group",
        "",
        "| group | n cells | median genes detected (of 200) |",
        "|---|---|---|",
    ]
    for k in groups:
        m = labels == k
        detected = (X[m] > 0).sum(axis=1)
        lines.append(f"| {k} | {int(m.sum())} | {float(np.median(detected)):.0f} |")
        print(f"{k}: n={int(m.sum())}, "
              f"median detected genes={float(np.median(detected)):.0f}")

    lines += [
        "",
        "## Response score by dose (projection onto drug direction)",
        "",
        "| dose | median score | q25 | q75 | frac > vehicle q95 | "
        "frac > vehicle q99 | frac > half effect |",
        "|---|---|---|---|---|---|---|",
    ]
    print("\nScore by dose:")
    for k in ["vehicle", "10nM", "100nM", "1000nM", "10000nM"]:
        m = labels == k
        s = score[m]
        row = (
            f"| {k} | {float(np.median(s)):.2f} | "
            f"{float(np.quantile(s, 0.25)):.2f} | "
            f"{float(np.quantile(s, 0.75)):.2f} | "
            f"{float(np.mean(s > q95)):.2f} | "
            f"{float(np.mean(s > q99)):.2f} | "
            f"{float(np.mean(s > 0.5 * effect_size)):.2f} |"
        )
        lines.append(row)
        print(row)

    lines += ["", "## Top dose by replicate", "",
              "| replicate | n | median score | frac > vehicle q95 |",
              "|---|---|---|---|"]
    for r in sorted(set(rep[top])):
        m = top & (rep == r)
        s = score[m]
        lines.append(
            f"| {r} | {int(m.sum())} | {float(np.median(s)):.2f} | "
            f"{float(np.mean(s > q95)):.2f} |"
        )
        print(f"rep {r}: n={int(m.sum())}, median={float(np.median(s)):.2f}, "
              f"frac>q95={float(np.mean(s > q95)):.2f}")

    phase = np.where(
        (g2m > g1s) & (g2m > 0), "G2M",
        np.where(g1s > 0, "S", "G1"),
    )
    lines += ["", "## Top dose by cell-cycle phase", "",
              "| phase | n | median score | frac > vehicle q95 |",
              "|---|---|---|---|"]
    for ph in ["G1", "S", "G2M"]:
        m = top & (phase == ph)
        if m.sum() == 0:
            continue
        s = score[m]
        lines.append(
            f"| {ph} | {int(m.sum())} | {float(np.median(s)):.2f} | "
            f"{float(np.mean(s > q95)):.2f} |"
        )
        print(f"phase {ph}: n={int(m.sum())}, "
              f"median={float(np.median(s)):.2f}, "
              f"frac>q95={float(np.mean(s > q95)):.2f}")

    with open(os.path.join(args.outdir, "dacinostat_summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    with open(os.path.join(args.outdir, "dacinostat_scores.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "replicate", "score", "dist_to_vehicle"])
        for lab, r, s, dd in zip(labels, rep, score, dist):
            w.writerow([lab, r, f"{s:.4f}", f"{dd:.4f}"])

    # --- Figures ---
    # 1. PCA (numpy SVD), vehicle vs top dose
    keep = veh | top
    Xp = X[keep]
    lab_p = labels[keep]
    Xc = Xp - Xp.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    pcs = U[:, :2] * S[:2]
    var_exp = (S ** 2) / (S ** 2).sum()
    fig, ax = plt.subplots(figsize=(7, 6))
    for lab, color in [("vehicle", "#888888"), ("10000nM", "#c0392b")]:
        m = lab_p == lab
        ax.scatter(pcs[m, 0], pcs[m, 1], s=4, alpha=0.4, color=color, label=lab)
    ax.set_xlabel(f"PC1 ({var_exp[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.0%} of variance)")
    ax.set_title(f"{drug} in {line}: single cells, top dose vs vehicle")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "dacinostat_pca.png"), dpi=150)
    plt.close(fig)
    print("PCA variance explained:", var_exp[:2])

    # 2. Score histograms per dose
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(
        min(score.min(), -1), max(score.max(), effect_size * 1.2), 60
    )
    for k, color in [
        ("vehicle", "#888888"), ("10nM", "#7fb3d5"), ("100nM", "#2e86c1"),
        ("1000nM", "#e67e22"), ("10000nM", "#c0392b"),
    ]:
        m = labels == k
        ax.hist(score[m], bins=bins, density=True, histtype="step",
                linewidth=1.5, color=color, label=k)
    ax.axvline(q95, color="black", linestyle="--", linewidth=1,
               label="vehicle q95")
    ax.axvline(0.5 * effect_size, color="black", linestyle=":", linewidth=1,
               label="half effect")
    ax.set_xlabel("Response score (movement along the drug direction)")
    ax.set_ylabel("Density")
    ax.set_title(f"{drug} in {line}: per-cell response score by dose")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "dacinostat_score_hist.png"), dpi=150)
    plt.close(fig)

    # 3. Top 3 moving genes, vehicle vs top dose
    top_genes = np.argsort(-np.abs(d))[:3]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, gi in zip(axes, top_genes):
        ax.hist(X[veh, gi], bins=30, density=True, alpha=0.5,
                color="#888888", label="vehicle")
        ax.hist(X[top, gi], bins=30, density=True, alpha=0.5,
                color="#c0392b", label="10uM")
        ax.set_title(f"{gene_names[gi]} (shift {d[gi]:+.2f})")
        ax.set_xlabel("Log expression")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    fig.suptitle(f"{drug} in {line}: top moving genes, one cell at a time")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "dacinostat_top_genes.png"), dpi=150)
    plt.close(fig)

    print("Wrote", args.outdir)


if __name__ == "__main__":
    main()
