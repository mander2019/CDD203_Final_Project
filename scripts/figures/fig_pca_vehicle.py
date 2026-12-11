"""Mean-expression PCA with the vehicle conditions marked.

Regenerates the three-line cloud figure from cluster_conditions.py,
but marks the three vehicle conditions (one per line) as black
diamonds so the figure states what it shows: all 2,259 conditions,
vehicle and drug-treated, coloured by cell line.

Usage (from the project root, Mac .venv python):
    .venv/bin/python scripts/fig_pca_vehicle.py
Writes results/condition_clustering/pca_x_vehicle.png.
"""

import argparse
import csv
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="results/averaged/averaged.h5ad")
    p.add_argument("--genes", default="results/mechanism/selected_genes.csv")
    p.add_argument("--out", default="results/condition_clustering/pca_x_vehicle.png")
    return p.parse_args()


def decode_str_array(arr):
    return np.array(
        [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr],
        dtype=object,
    )


def read_cat_col(f, name):
    grp = f["obs"][name]
    cats = decode_str_array(grp["categories"][:])
    codes = grp["codes"][:]
    return cats[codes]


def read_csr_rows(f, row_idx, gene_cols, group="X"):
    """Dense (n_rows x len(gene_cols)) matrix for the given sorted rows."""
    out = np.zeros((len(row_idx), len(gene_cols)), dtype=np.float64)
    if len(row_idx) == 0:
        return out
    indptr = f[group]["indptr"][:]
    indices = f[group]["indices"]
    data = f[group]["data"]
    runs = []
    start = 0
    for i in range(1, len(row_idx) + 1):
        if i == len(row_idx) or row_idx[i] != row_idx[i - 1] + 1:
            runs.append((start, i))
            start = i
    for a, b in runs:
        r0 = int(row_idx[a])
        r1 = int(row_idx[b - 1]) + 1
        s = int(indptr[r0])
        e = int(indptr[r1])
        if e <= s:
            continue
        cols = indices[s:e]
        vals = data[s:e]
        counts = np.diff(indptr[r0:r1 + 1])
        row_ids = np.repeat(np.arange(r0, r1), counts)
        keep = np.isin(cols, gene_cols)
        cols = cols[keep]
        vals = vals[keep]
        row_ids = row_ids[keep]
        pos = np.searchsorted(gene_cols, cols)
        out[row_ids - r0 + a, pos] = vals
    return out


def pca_scores(X, npc):
    """Centered PCA via SVD. Returns (scores, variance-explained)."""
    Xc = X - X.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    var_exp = (S ** 2) / (S ** 2).sum()
    return U[:, :npc] * S[:npc], var_exp


def main():
    args = parse_args()
    with open(args.genes, newline="") as fh:
        genes = [row["gene"] for row in csv.DictReader(fh)]
    f = h5py.File(args.data, "r")
    var_index = decode_str_array(f["var/index/values"][:])
    gene_to_col = {g: i for i, g in enumerate(var_index)}
    pairs = sorted((gene_to_col[g], g) for g in genes)
    gene_cols = np.array([c for c, _ in pairs], dtype=np.int64)
    cell_type = read_cat_col(f, "cell_type")
    is_veh = f["obs/is_vehicle"][:]
    n = len(cell_type)
    rows = np.arange(n)
    M = read_csr_rows(f, rows, gene_cols, group="X")
    f.close()
    print(f"Conditions: {n}; genes: {len(genes)}")
    M_pc, M_var = pca_scores(M, 2)
    print(f"PC1 {M_var[0]:.1%}, PC2 {M_var[1]:.1%}")

    colors = {"A549": "#1f77b4", "K562": "#2ca02c", "MCF7": "#9467bd"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for line in ["A549", "K562", "MCF7"]:
        m = (cell_type == line) & (~is_veh)
        ax.scatter(M_pc[m, 0], M_pc[m, 1], s=8, c=colors[line],
                   label=f"{line} (drug-treated)", alpha=0.7)
    ax.scatter(M_pc[is_veh, 0], M_pc[is_veh, 1], s=120, marker="D",
               c="black", label="Vehicle", zorder=5)
    ax.set_xlabel(f"PC1 ({M_var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({M_var[1]:.1%})")
    ax.set_title("Mean expression PCA, all 2,259 conditions\n"
                 "(vehicle + drug-treated), coloured by cell line")
    ax.legend(loc="lower right", markerscale=1.2, fontsize=9,
              framealpha=0.95)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
