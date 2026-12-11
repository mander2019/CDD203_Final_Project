"""Cluster the averaged conditions and see what appears.

Questions: do conditions cluster by drug, by cell type, or by dose? Do
low-dose conditions cluster with vehicle? The script clusters the
2,259 averaged conditions twice, once on the response profiles (log
fold change vs same-line vehicle) and once on the mean log expression,
and scores each clustering against the known labels (cell type,
pathway, target, dose) with the adjusted Rand index. It also measures
distance to vehicle by dose and runs a nearest-neighbour test on the
top-dose rows.

Reads the averaged file with h5py only, pulling the 200 response
genes for all conditions plus the few obs columns that label them. No
anndata, no full-matrix reads.

Usage (from the project root):
    .venv/bin/python scripts/cluster_conditions.py
"""

import argparse
import csv
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="results/averaged/averaged.h5ad")
    p.add_argument("--genes", default="results/mechanism/selected_genes.csv")
    p.add_argument("--master", default="results/h5ad_summary/drug_master_list.csv")
    p.add_argument("--npc", type=int, default=20)
    p.add_argument("--outdir", default="results/condition_clustering")
    return p.parse_args()


def decode_str_array(arr):
    out = []
    for v in arr:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return np.array(out, dtype=object)


def read_cat_col(f, name):
    """An obs categorical column as an array of strings."""
    grp = f["obs"][name]
    cats = decode_str_array(grp["categories"][:])
    codes = grp["codes"][:]
    return cats[codes]


def read_csr_rows(f, row_idx, gene_cols, group="X"):
    """Dense (n_rows x len(gene_cols)) matrix for the given sorted rows.

    Reads only the CSR spans for runs of consecutive rows.
    gene_cols must be sorted.
    """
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
    """Centered PCA via SVD. Returns (scores, variance-explained ratios)."""
    Xc = X - X.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    var_exp = (S ** 2) / (S ** 2).sum()
    return U[:, :npc] * S[:npc], var_exp


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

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
    thin = f["obs/thin"][:]
    rep_corr = f["obs/rep_corr"][:]

    n = len(cell_type)
    rows = np.arange(n)
    print(f"Conditions: {n}")
    R = read_csr_rows(f, rows, gene_cols, group="layers/response")
    M = read_csr_rows(f, rows, gene_cols, group="X")
    f.close()
    print(f"Response matrix: {R.shape}; mean-expression matrix: {M.shape}")

    pathway = np.array(
        [pathway_of.get(p, "") for p in product], dtype=object
    )
    target = np.array([target_of.get(p, "") for p in product], dtype=object)
    is_drug = ~is_veh

    # --- PCA + KMeans on both views ---
    R_pc, R_var = pca_scores(R, args.npc)
    M_pc, M_var = pca_scores(M, args.npc)
    print(f"Response PCs: first 2 explain {R_var[0]:.1%}, {R_var[1]:.1%}; "
          f"top {args.npc} explain {R_var[:args.npc].sum():.1%}")
    print(f"Mean-expr PCs: first 2 explain {M_var[0]:.1%}, {M_var[1]:.1%}; "
          f"top {args.npc} explain {M_var[:args.npc].sum():.1%}")

    clusters = {}
    for k in [3, 10, 16]:
        lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(R_pc)
        clusters[f"resp_k{k}"] = lab
    for k in [3, 10]:
        lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(M_pc)
        clusters[f"x_k{k}"] = lab

    # --- Adjusted Rand index vs the known labels ---
    ari_rows = []
    for name, lab in clusters.items():
        row = {"clustering": name}
        row["vs_cell_type"] = adjusted_rand_score(cell_type, lab)
        row["vs_pathway"] = adjusted_rand_score(
            pathway[is_drug], lab[is_drug]
        )
        row["vs_target"] = adjusted_rand_score(target[is_drug], lab[is_drug])
        row["vs_dose"] = adjusted_rand_score(dose.astype(int), lab)
        ari_rows.append(row)
        print(f"{name}: ARI cell_type={row['vs_cell_type']:.3f} "
              f"pathway={row['vs_pathway']:.3f} target={row['vs_target']:.3f} "
              f"dose={row['vs_dose']:.3f}")
    for k in [10, 16]:
        s = silhouette_score(R_pc, clusters[f"resp_k{k}"])
        print(f"resp_k{k} silhouette: {s:.3f}")

    # --- Distance to vehicle by dose ---
    # Response space: vehicle rows are exactly zero, so the distance to
    # vehicle is the row norm.
    dist_resp = np.linalg.norm(R, axis=1)
    # Mean-expression space: distance to the same line's vehicle mean.
    dist_x = np.zeros(n)
    for line in sorted(set(cell_type)):
        m_line = cell_type == line
        vmean = M[m_line & is_veh].mean(axis=0)
        dist_x[m_line] = np.linalg.norm(M[m_line] - vmean, axis=1)
    print("\nDistance to vehicle by dose (response space):")
    dist_table = []
    for d in [0, 10, 100, 1000, 10000]:
        m = dose == d
        dist_table.append((d, int(m.sum()),
                           float(np.median(dist_resp[m])),
                           float(np.quantile(dist_resp[m], 0.25)),
                           float(np.quantile(dist_resp[m], 0.75))))
        print(f"  dose {d}: n={int(m.sum())}, median={dist_table[-1][2]:.2f}, "
              f"IQR {dist_table[-1][3]:.2f}-{dist_table[-1][4]:.2f}")

    # --- Do low-dose conditions land in a cluster with vehicle? ---
    print("\nFraction of conditions sharing a cluster with a vehicle row "
          "(response clustering):")
    veh_share = {}
    for k in [10, 16]:
        lab = clusters[f"resp_k{k}"]
        veh_clusters = set(lab[is_veh])
        veh_share[k] = {}
        for d in [10, 100, 1000, 10000]:
            m = dose == d
            frac = float(np.mean([c in veh_clusters for c in lab[m]]))
            veh_share[k][d] = frac
            print(f"  k={k} dose {d}: {frac:.2f}")

    # --- Nearest-neighbour test on top-dose rows (response PCs) ---
    top_mask = is_drug & (dose == 10000)
    top_idx = np.where(top_mask)[0]
    P = R_pc[top_idx]
    # Pairwise distances (564 x 564, fine).
    sq = (P ** 2).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0))
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(axis=1)
    nn_drug = product[top_idx][nn]
    nn_line = cell_type[top_idx][nn]
    nn_path = pathway[top_idx][nn]
    nn_targ = target[top_idx][nn]
    own_drug = product[top_idx]
    own_line = cell_type[top_idx]
    own_path = pathway[top_idx]
    own_targ = target[top_idx]
    nn_res = {
        "same_drug_other_line": float(np.mean(
            (nn_drug == own_drug) & (nn_line != own_line))),
        "same_target": float(np.mean(nn_targ == own_targ)),
        "same_pathway": float(np.mean(nn_path == own_path)),
        "same_line": float(np.mean(nn_line == own_line)),
    }
    print("\nTop-dose nearest neighbour (response PCs):")
    for k, v in nn_res.items():
        print(f"  {k}: {v:.3f}")

    # --- Cluster composition (response, k=10) ---
    lab10 = clusters["resp_k10"]
    comp_rows = []
    for c in range(10):
        m = lab10 == c
        ct = {t: int((cell_type[m] == t).sum()) for t in sorted(set(cell_type))}
        pw = {}
        for p in pathway[m & is_drug]:
            pw[p] = pw.get(p, 0) + 1
        top_pw = sorted(pw.items(), key=lambda kv: -kv[1])[:3]
        dd = {int(d): int((dose[m] == d).sum()) for d in [0, 10, 100, 1000, 10000]}
        comp_rows.append({
            "cluster": c, "n": int(m.sum()),
            "n_vehicle": int((m & is_veh).sum()),
            "cell_types": ct, "top_pathways": top_pw, "doses": dd,
        })
        print(f"cluster {c}: n={int(m.sum())} vehicle={int((m & is_veh).sum())} "
              f"lines={ct} top_pathways={top_pw} doses={dd}")

    # --- Write outputs ---
    with open(os.path.join(args.outdir, "cluster_assignments.csv"),
              "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_type", "product_name", "dose", "is_vehicle",
                    "thin", "rep_corr", "pathway_level_1", "target",
                    "cluster_resp_k3", "cluster_resp_k10", "cluster_resp_k16",
                    "cluster_x_k3", "cluster_x_k10",
                    "dist_to_vehicle_resp", "dist_to_vehicle_x"])
        for i in range(n):
            w.writerow([
                cell_type[i], product[i], int(dose[i]), bool(is_veh[i]),
                bool(thin[i]),
                f"{rep_corr[i]:.3f}" if np.isfinite(rep_corr[i]) else "",
                pathway[i], target[i],
                int(clusters["resp_k3"][i]), int(clusters["resp_k10"][i]),
                int(clusters["resp_k16"][i]), int(clusters["x_k3"][i]),
                int(clusters["x_k10"][i]),
                f"{dist_resp[i]:.2f}", f"{dist_x[i]:.2f}",
            ])

    lines = [
        "# Condition clustering: averaged data",
        "",
        f"Conditions: {n}; genes: {len(genes)} (mechanism preselection)",
        f"Response PCs: top {args.npc} explain {R_var[:args.npc].sum():.1%} "
        f"(PC1 {R_var[0]:.1%}, PC2 {R_var[1]:.1%})",
        f"Mean-expression PCs: top {args.npc} explain "
        f"{M_var[:args.npc].sum():.1%} (PC1 {M_var[0]:.1%}, "
        f"PC2 {M_var[1]:.1%})",
        "",
        "## How well do the clusters match the known labels? "
        "(adjusted Rand index, 1 = perfect match, 0 = chance)",
        "",
        "| clustering | cell type | pathway | target | dose |",
        "|---|---|---|---|---|",
    ]
    for r in ari_rows:
        lines.append(
            f"| {r['clustering']} | {r['vs_cell_type']:.3f} | "
            f"{r['vs_pathway']:.3f} | {r['vs_target']:.3f} | "
            f"{r['vs_dose']:.3f} |"
        )
    lines += [
        "",
        "## Distance to vehicle by dose (response space, row norm)",
        "",
        "| dose | n | median | q25 | q75 |",
        "|---|---|---|---|---|",
    ]
    for d, cnt, med, q25, q75 in dist_table:
        lines.append(f"| {d} | {cnt} | {med:.2f} | {q25:.2f} | {q75:.2f} |")
    lines += [
        "",
        "## Fraction of conditions sharing a cluster with a vehicle row",
        "",
        "| dose | k=10 | k=16 |",
        "|---|---|---|",
    ]
    for d in [10, 100, 1000, 10000]:
        lines.append(
            f"| {d} | {veh_share[10][d]:.2f} | {veh_share[16][d]:.2f} |"
        )
    lines += [
        "",
        "## Top-dose nearest neighbour (response PCs, 564 rows)",
        "",
        "| neighbour is... | fraction |",
        "|---|---|",
    ]
    for k, v in nn_res.items():
        lines.append(f"| {k} | {v:.3f} |")
    lines += [
        "",
        "## Response clusters, k=10: composition",
        "",
        "| cluster | n | vehicle | lines (A549/K562/MCF7) | top pathways | "
        "doses (0/10/100/1000/10000) |",
        "|---|---|---|---|---|---|",
    ]
    for c in comp_rows:
        ct = c["cell_types"]
        pw = ", ".join(f"{p} ({n})" for p, n in c["top_pathways"])
        dd = c["doses"]
        lines.append(
            f"| {c['cluster']} | {c['n']} | {c['n_vehicle']} | "
            f"{ct.get('A549', 0)}/{ct.get('K562', 0)}/{ct.get('MCF7', 0)} | "
            f"{pw} | "
            f"{dd[0]}/{dd[10]}/{dd[100]}/{dd[1000]}/{dd[10000]} |"
        )
    with open(os.path.join(args.outdir, "clustering_summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # --- Figures ---
    dose_colors = {0: "#888888", 10: "#7fb3d5", 100: "#2e86c1",
                   1000: "#e67e22", 10000: "#c0392b"}
    line_colors = {"A549": "#2e86c1", "K562": "#27ae60", "MCF7": "#8e44ad"}

    def scatter(ax, X2, color_by, title, legend_labels=None):
        for val in sorted(set(color_by), key=str):
            m = np.array(color_by) == val
            c = None
            if val in line_colors:
                c = line_colors[val]
            elif val in dose_colors:
                c = dose_colors[val]
            ax.scatter(X2[m, 0], X2[m, 1], s=8, alpha=0.55, c=c, label=val)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(title)
        if legend_labels is not False:
            ax.legend(markerscale=2, fontsize=8, loc="best")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, R_pc[:, :2], cell_type,
            "Response PCs, coloured by cell line")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_resp_celltype.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, R_pc[:, :2], dose.astype(int),
            "Response PCs, coloured by dose")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_resp_dose.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, R_pc[:, :2], clusters["resp_k10"],
            "Response PCs, coloured by KMeans cluster (k=10)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_resp_cluster.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(ax, M_pc[:, :2], cell_type,
            "Mean-expression PCs, coloured by cell line")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "pca_x_celltype.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ds = [d for d, _, _, _, _ in dist_table]
    meds = [m for _, _, m, _, _ in dist_table]
    q25s = [q for _, _, _, q, _ in dist_table]
    q75s = [q for _, _, _, _, q in dist_table]
    x = np.arange(len(ds))
    ax.errorbar(x, meds,
                yerr=[np.array(meds) - np.array(q25s),
                      np.array(q75s) - np.array(meds)],
                fmt="o-", color="#2e86c1", capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(["vehicle"] + [f"{d} nM" for d in ds[1:]])
    ax.set_ylabel("Distance to vehicle (response row norm)")
    ax.set_title("Conditions move away from vehicle with dose")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "dist_by_dose.png"), dpi=150)
    plt.close(fig)

    print("Wrote", args.outdir)


if __name__ == "__main__":
    main()
