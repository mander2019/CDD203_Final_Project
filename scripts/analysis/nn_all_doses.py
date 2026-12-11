"""Nearest-neighbour test, top-dose queries against all doses.

Extends the top-dose-only test in cluster_conditions.py: the query set
is still the 564 top-dose drug conditions, but the candidate pool is
all 2,256 drug-treated conditions (all doses), so a condition can match
the same drug in the same line at a different dose. That makes
"same drug, same line" a meaningful category, which is impossible in
the top-dose-only test (each drug x line appears once at top dose).

Vehicle rows are excluded from the candidate pool (they have no drug
and sit at exactly zero in response space).

Usage (from the project root, Mac .venv python):
    .venv/bin/python scripts/nn_all_doses.py
Writes results/condition_clustering/nn/nn_all_doses.md and nn_all_doses.json.
"""

import argparse
import csv
import json
import os

import h5py
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="results/averaged/averaged.h5ad")
    p.add_argument("--genes", default="results/mechanism/selected_genes.csv")
    p.add_argument("--master", default="results/h5ad_summary/drug_master_list.csv")
    p.add_argument("--npc", type=int, default=20)
    p.add_argument("--outdir", default="results/condition_clustering/nn")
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
    pathway_of = {}
    target_of = {}
    with open(args.master, newline="") as fh:
        for row in csv.DictReader(fh):
            pathway_of[row["product_name"]] = row["pathway_level_1"]
            target_of[row["product_name"]] = row["target"]

    f = h5py.File(args.data, "r")
    var_index = decode_str_array(f["var/index/values"][:])
    gene_to_col = {g: i for i, g in enumerate(var_index)}
    pairs = sorted((gene_to_col[g], g) for g in genes)
    gene_cols = np.array([c for c, _ in pairs], dtype=np.int64)
    cell_type = read_cat_col(f, "cell_type")
    product = read_cat_col(f, "product_name")
    dose = f["obs/dose"][:]
    is_veh = f["obs/is_vehicle"][:]
    n = len(cell_type)
    rows = np.arange(n)
    R = read_csr_rows(f, rows, gene_cols, group="layers/response")
    f.close()
    pathway = np.array(
        [pathway_of.get(p, "") for p in product], dtype=object)
    target = np.array(
        [target_of.get(p, "") for p in product], dtype=object)
    R_pc, R_var = pca_scores(R, args.npc)
    print(f"Response PCs: top {args.npc} explain "
          f"{R_var[:args.npc].sum():.1%}")

    is_drug = ~is_veh
    cand_idx = np.where(is_drug)[0]
    top_idx = np.where(is_drug & (dose == 10000))[0]
    P = R_pc[top_idx]
    C = R_pc[cand_idx]
    # Pairwise distances (564 x 2256).
    sq_p = (P ** 2).sum(axis=1)
    sq_c = (C ** 2).sum(axis=1)
    D = np.sqrt(np.maximum(
        sq_p[:, None] + sq_c[None, :] - 2 * P @ C.T, 0))
    # Exclude the query row itself from the candidates.
    cand_pos = {int(idx): j for j, idx in enumerate(cand_idx)}
    for i, idx in enumerate(top_idx):
        D[i, cand_pos[int(idx)]] = np.inf
    nn = D.argmin(axis=1)
    nn_idx = cand_idx[nn]
    nn_drug = product[nn_idx]
    nn_line = cell_type[nn_idx]
    nn_dose = dose[nn_idx]
    nn_path = pathway[nn_idx]
    nn_targ = target[nn_idx]
    own_drug = product[top_idx]
    own_line = cell_type[top_idx]
    own_path = pathway[top_idx]
    own_targ = target[top_idx]
    res = {
        "same_drug_same_line": float(np.mean(
            (nn_drug == own_drug) & (nn_line == own_line))),
        "same_drug_other_line": float(np.mean(
            (nn_drug == own_drug) & (nn_line != own_line))),
        "same_line": float(np.mean(nn_line == own_line)),
        "same_line_other_drug": float(np.mean(
            (nn_line == own_line) & (nn_drug != own_drug))),
        "same_target": float(np.mean(nn_targ == own_targ)),
        "same_pathway": float(np.mean(nn_path == own_path)),
    }
    # Dose of the nearest neighbour, for the same-drug-same-line hits.
    same = (nn_drug == own_drug) & (nn_line == own_line)
    nn_dose_same = nn_dose[same]
    dose_counts = {int(d): int((nn_dose_same == d).sum())
                   for d in [10, 100, 1000, 10000]}
    print("\nTop-dose queries vs all-dose candidates (response PCs):")
    for k, v in res.items():
        print(f"  {k}: {v:.3f}")
    print(f"  n queries: {len(top_idx)}; n candidates: {len(cand_idx)}")
    print(f"  same-drug-same-line neighbour dose counts: {dose_counts}")

    # --- Test B: whole dose range, no vehicle ---
    # Queries and candidates are both all drug-treated conditions.
    Q = R_pc[cand_idx]
    sq_q = (Q ** 2).sum(axis=1)
    D2 = np.sqrt(np.maximum(
        sq_q[:, None] + sq_q[None, :] - 2 * Q @ Q.T, 0))
    np.fill_diagonal(D2, np.inf)
    nn2 = D2.argmin(axis=1)
    nn2_idx = cand_idx[nn2]
    nn2_drug = product[nn2_idx]
    nn2_line = cell_type[nn2_idx]
    nn2_path = pathway[nn2_idx]
    nn2_targ = target[nn2_idx]
    own2_drug = product[cand_idx]
    own2_line = cell_type[cand_idx]
    own2_path = pathway[cand_idx]
    own2_targ = target[cand_idx]
    res2 = {
        "same_drug_same_line": float(np.mean(
            (nn2_drug == own2_drug) & (nn2_line == own2_line))),
        "same_drug_other_line": float(np.mean(
            (nn2_drug == own2_drug) & (nn2_line != own2_line))),
        "same_line": float(np.mean(nn2_line == own2_line)),
        "same_line_other_drug": float(np.mean(
            (nn2_line == own2_line) & (nn2_drug != own2_drug))),
        "same_target": float(np.mean(nn2_targ == own2_targ)),
        "same_pathway": float(np.mean(nn2_path == own2_path)),
    }
    print("\nWhole dose range, no vehicle (response PCs):")
    for k, v in res2.items():
        print(f"  {k}: {v:.3f}")
    print(f"  n queries and candidates: {len(cand_idx)}")

    os.makedirs(args.outdir, exist_ok=True)
    out = {
        "n_queries": int(len(top_idx)),
        "n_candidates": int(len(cand_idx)),
        "fractions": res,
        "same_drug_same_line_nn_dose_counts": dose_counts,
        "whole_dose_range": {
            "n_queries": int(len(cand_idx)),
            "n_candidates": int(len(cand_idx)),
            "fractions": res2,
        },
    }
    with open(os.path.join(args.outdir, "nn_all_doses.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    lines = [
        "# Nearest neighbour: top-dose queries vs all-dose candidates",
        "",
        f"Queries: {len(top_idx)} top-dose drug conditions. Candidates: "
        f"{len(cand_idx)} drug-treated conditions at all doses. Vehicle "
        f"excluded. Response PCs (20).",
        "",
    ]
    for k, v in res.items():
        lines.append(f"- {k}: {v:.3f}")
    lines.append("")
    lines.append(f"Same-drug-same-line neighbour dose counts: {dose_counts}")
    lines.append("")
    lines.append("# Whole dose range, no vehicle")
    lines.append("")
    lines.append(f"Queries and candidates: {len(cand_idx)} drug-treated "
                 f"conditions at all doses. Vehicle excluded. "
                 f"Response PCs (20).")
    lines.append("")
    for k, v in res2.items():
        lines.append(f"- {k}: {v:.3f}")
    with open(os.path.join(args.outdir, "nn_all_doses.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Wrote {args.outdir}/nn_all_doses.json and nn_all_doses.md")


if __name__ == "__main__":
    main()
