"""Gene-class summary of dying vs vehicle differential expression.

Reads the dying-vs-vehicle DE table (12,965 genes) and summarizes, for each
gene class (MSigDB Hallmark sets, KEGG apoptosis, and custom classes), whether
the class is over- or under-expressed in dying cells relative to vehicle.

Usage (from the project root):
    .venv/bin/python scripts/analysis/de_gene_classes.py \
        --de results/single_cell/dying_de/de_dying_vs_vehicle.csv \
        --hallmark data/hallmark.gmt --kegg data/kegg_apoptosis.txt \
        --outdir results/single_cell/gene_classes

Outputs (in --outdir):
  de_class_summary.csv   one row per class
  de_apoptosis_genes.csv all apoptosis/cell-death genes with their DE values
  de_class_median_logfc.png  median logfc per class, sorted
  de_class_summary.md    short write-up
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--de",
                   default="results/single_cell/dying_de/de_dying_vs_vehicle.csv",
                   help="dying-vs-vehicle DE table")
    p.add_argument("--hallmark", default="data/hallmark.gmt",
                   help="MSigDB Hallmark GMT file")
    p.add_argument("--kegg", default="data/kegg_apoptosis.txt",
                   help="KEGG apoptosis (hsa04210) gene list")
    p.add_argument("--outdir", default="results/single_cell/gene_classes")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    DE = args.de
    GMT = args.hallmark
    KEGG = args.kegg

    de = pd.read_csv(DE)
    de = de.set_index("gene")
    print(f"DE table: {len(de)} genes")

    # ---------- gene sets ----------
    def parse_gmt(path):
        sets = {}
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                name = parts[0].replace("HALLMARK_", "").replace("_", " ").title()
                genes = [g for g in parts[2:] if g]
                sets[name] = genes
        return sets

    hallmark = parse_gmt(GMT)
    print(f"Hallmark sets: {len(hallmark)}")

    def parse_kegg_genes(path):
        genes = []
        in_gene = False
        with open(path) as f:
            for line in f:
                if line.startswith("GENE"):
                    in_gene = True
                    body = line[12:]
                elif in_gene and line.startswith("            "):
                    body = line[12:]
                elif in_gene:
                    break
                else:
                    continue
                m = re.match(r"\s*\d+\s+([A-Z0-9\-\.]+)[;\s]", body)
                if m:
                    genes.append(m.group(1))
        return genes

    kegg_apop = parse_kegg_genes(KEGG)
    print(f"KEGG apoptosis genes: {len(kegg_apop)}")

    # custom classes, defined by symbol pattern or curated list
    custom = {}
    custom["Mitochondrial (MT-)"] = [g for g in de.index if g.startswith("MT-")]
    custom["Ribosomal (RPL/RPS/MRPL/MRPS)"] = [
        g for g in de.index
        if g.startswith(("RPL", "RPS", "MRPL", "MRPS"))
    ]
    # classic stress / cell-death signalling genes, curated from the literature
    stress = """HSPA1A HSPA1B HSPA5 HSPA6 HSPA8 HSPB1 HSPD1 HSPE1 DNAJB1 DNAJA1
DDIT3 ATF4 ATF3 ATF6 XBP1 HMOX1 NFE2L2 SOD1 SOD2 CAT GPX1 GADD45A GADD45B
CDKN1A TP53 FOS JUN EGR1 TXNRD1 NQO1 PRDX1 PRDX3 SESN2""".split()
    custom["Stress response (heat shock / UPR / oxidative)"] = stress
    # well-established nuclear-retained long non-coding RNAs
    lncrna = """NEAT1 MALAT1 FTX XIST MEG3 H19 KCNQ1OT1 FIRRE NORAD MIAT TUG1 GAS5
SNHG1 SNHG5 SNHG6 SNHG7 SNHG12 SNHG14 SNHG16 ZFAS1 OIP5-AS1 LINC00152
LINC00657 LINC00899 DLEU2 PVT1 HOTAIR HOTTIP CDKN2B-AS1 LINC00486""".split()
    custom["Nuclear lncRNAs"] = lncrna
    # chromatin / transcriptional regulators, curated from EpiFactors-style lists
    chrom = """SMYD3 CUX1 JMJD1C NCOA3 MED13L BPTF ZMYND8 KMT2A KMT2D KMT2C KMT2B
EP300 CREBBP HDAC1 HDAC2 HDAC3 CHD1 CHD4 CHD8 SMARCA4 SMARCA5 ARID1A ARID1B
ARID2 KDM1A KDM5A KDM5B KDM6A SETD1A SETD2 ASH1L NSD1 WHSC1 EZH2 SUZ12
BRD2 BRD4 CTCF YY1 REST SIN3A NCOR1 NCOR2 TET1 TET2 DNMT1 DNMT3A DNMT3B""".split()
    custom["Chromatin / transcriptional regulators"] = chrom

    # apoptosis / cell-death class: union of Hallmark apoptosis and KEGG apoptosis
    hallmark_apop = hallmark.get("Apoptosis", [])
    apop_genes = sorted(set(hallmark_apop) | set(kegg_apop))
    custom["Apoptosis / cell death (Hallmark + KEGG)"] = apop_genes

    # ---------- class summary ----------
    all_logfc = de["logfc"].values
    bg_median = float(np.median(all_logfc))
    rows = []
    for label, genes in list(hallmark.items()) + list(custom.items()):
        present = [g for g in genes if g in de.index]
        if not present:
            continue
        sub = de.loc[present]
        med = float(sub["logfc"].median())
        mean = float(sub["logfc"].mean())
        sig = sub[sub["fdr"] < 0.05]
        n_up = int(((sig["logfc"] > 0)).sum())
        n_down = int(((sig["logfc"] < 0)).sum())
        n_sig = int(len(sig))
        med_det = float(sub["det_diff"].median())
        # Mann-Whitney U: this class's logfc vs all other genes
        other = de.loc[~de.index.isin(present), "logfc"].values
        try:
            _, p_mw = mannwhitneyu(sub["logfc"].values, other, alternative="two-sided")
        except ValueError:
            p_mw = np.nan
        top_up = sub.sort_values("logfc", ascending=False).head(3)
        top_down = sub.sort_values("logfc").head(3)
        rows.append({
            "class": label,
            "n_in_set": len(genes),
            "n_in_de": len(present),
            "median_logfc": round(med, 3),
            "mean_logfc": round(mean, 3),
            "median_logfc_minus_bg": round(med - bg_median, 3),
            "n_sig": n_sig,
            "n_sig_up": n_up,
            "n_sig_down": n_down,
            "pct_sig_down": round(100 * n_down / len(present), 1),
            "median_det_diff": round(med_det, 3),
            "mw_p": p_mw,
            "top_up": "; ".join(f"{g} ({v:.2f})" for g, v in zip(top_up.index, top_up["logfc"])),
            "top_down": "; ".join(f"{g} ({v:.2f})" for g, v in zip(top_down.index, top_down["logfc"])),
        })

    summary = pd.DataFrame(rows).sort_values("median_logfc")
    summary.to_csv(os.path.join(args.outdir, "de_class_summary.csv"), index=False)
    print(f"Classes summarized: {len(summary)}")
    print(f"Background median logfc: {bg_median:.3f}")
    print(summary[["class", "n_in_de", "median_logfc", "n_sig_up", "n_sig_down"]].to_string(index=False))

    # ---------- apoptosis detail ----------
    apop = de.loc[[g for g in apop_genes if g in de.index]].copy()
    apop = apop.sort_values("logfc")
    apop_out = apop.reset_index()[[
        "gene", "logfc", "fdr", "det_dying", "det_control", "det_diff",
        "logfc_A549", "logfc_K562", "logfc_MCF7", "consistent",
    ]].round(4)
    apop_out.to_csv(os.path.join(args.outdir, "de_apoptosis_genes.csv"), index=False)
    print(f"\nApoptosis genes in DE table: {len(apop_out)}")
    print("  sig up:", int(((apop['fdr'] < 0.05) & (apop['logfc'] > 0)).sum()),
          " sig down:", int(((apop['fdr'] < 0.05) & (apop['logfc'] < 0)).sum()),
          " not sig:", int((apop['fdr'] >= 0.05).sum()))
    print("  median logfc:", round(float(apop['logfc'].median()), 3))

    # ---------- figure: median logfc per class ----------
    # keep the most relevant classes for a readable figure: all custom + Hallmark
    # sets with |median - bg| >= 0.05 or apoptosis, sorted by median logfc
    plot_df = summary.copy()
    keep = plot_df["class"].isin(list(custom.keys())) | (plot_df["median_logfc_minus_bg"].abs() >= 0.08)
    plot_df = plot_df[keep].sort_values("median_logfc")
    colors = ["#c0392b" if v < bg_median else "#058488" for v in plot_df["median_logfc"]]
    fig, ax = plt.subplots(figsize=(9, max(5, 0.42 * len(plot_df))))
    y = np.arange(len(plot_df))
    ax.barh(y, plot_df["median_logfc"], color=colors, height=0.65)
    ax.axvline(bg_median, color="#052049", linestyle="--", linewidth=1.2,
               label=f"All genes median ({bg_median:.2f})")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(plot_df["class"], plot_df["n_in_de"])], fontsize=9)
    ax.set_xlabel("Median log fold change, dying vs vehicle", fontsize=10)
    ax.set_title("Gene classes in dying cells vs vehicle", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    for yi, v in zip(y, plot_df["median_logfc"]):
        ax.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(plot_df["median_logfc"].min() - 0.25, -0.4),
                max(plot_df["median_logfc"].max() + 0.35, 0.4))
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "de_class_median_logfc.png"), dpi=150)
    print("\nWrote de_class_summary.csv, de_apoptosis_genes.csv, de_class_median_logfc.png")
    print("to", args.outdir)


if __name__ == "__main__":
    main()
