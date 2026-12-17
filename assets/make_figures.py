#!/usr/bin/env python3
"""Generate the README figures: data preparation and ML architecture.

Writes data_preparation.png and ml_architecture.png next to this script.
Edit the text in the box() calls below and rerun to update the figures.
Numbers come from the validation run (Dec 15, 2026) and
results/mechanism/metrics.json.

Usage:
    .venv/bin/python assets/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent
NAVY = "#052049"   # UCSF Navy
TEAL = "#058488"   # UCSF Teal
LIGHT = "#E6E9ED"
WHITE = "white"


def box(ax, x, y, w, h, title, lines, face=WHITE, edge=NAVY, title_color=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=face, edgecolor=edge, linewidth=1.6))
    ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top",
            fontsize=12.5, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h - 0.62, "\n".join(lines), ha="center", va="top",
            fontsize=10.5, color="#222222", linespacing=1.45)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=18, linewidth=1.8, color=TEAL))


def data_preparation() -> None:
    fig, ax = plt.subplots(figsize=(11, 8.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.text(5.5, 8.0, "Data preparation", ha="center",
            fontsize=16, fontweight="bold", color=NAVY)

    box(ax, 2.6, 6.45, 5.8, 1.3, "sci-Plex 3 source file",
        ["581,777 cells x 58,347 genes",
         "188 drugs + vehicle, 4 doses, 3 cell lines, 2 replicates"],
        face=LIGHT)
    arrow(ax, 5.5, 6.45, 5.5, 6.25)
    box(ax, 2.6, 4.95, 5.8, 1.3, "Inspect and summarize",
        ["annotation counts, master drug list",
         "fetch SMILES (PubChem), Hallmark and KEGG gene sets"])
    arrow(ax, 5.5, 4.95, 5.5, 4.75)
    box(ax, 2.6, 3.45, 5.8, 1.3, "Cell quality control",
        ["mitochondrial threshold per line, set from vehicle cells",
         "exclude 10,247 cells (1.8%), keep 571,530"])
    arrow(ax, 5.5, 3.45, 5.5, 3.25)
    box(ax, 2.6, 1.95, 5.8, 1.3, "Normalize kept cells",
        ["scale each cell to 10,000 total counts, then log1p",
         "571,530 cells x 58,347 genes"])
    arrow(ax, 5.5, 1.95, 5.5, 1.8)
    box(ax, 2.6, 0.25, 5.8, 1.55, "Average per condition",
        ["2,259 conditions x 12,965 genes (1% detection filter)",
         "response = condition mean - same-line vehicle mean",
         "median replicate correlation 0.956"],
        face=LIGHT)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "data_preparation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ml_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.text(5.75, 7.4, "Mechanism classifier: features, models, validation",
            ha="center", fontsize=16, fontweight="bold", color=NAVY)

    box(ax, 0.3, 5.35, 3.4, 1.5, "Expression response",
        ["top-dose condition profile", "200 most variable",
         "response genes"], face=LIGHT)
    box(ax, 0.3, 3.35, 3.4, 1.5, "Drug structure",
        ["PubChem SMILES", "2048-bit Morgan fingerprint",
         "radius 2, with chirality"], face=LIGHT)
    box(ax, 0.3, 1.35, 3.4, 1.5, "Labels (what the drug affects)",
        ["pathway: 16 broad groups", "target: e.g. HDAC, JAK, Aurora",
         "one pathway + one target per drug"], face=LIGHT)

    box(ax, 4.35, 4.35, 3.1, 2.5, "Three feature sets",
        ["response only (200)", "structure only (2,048)",
         "combined (2,248)", "",
         "480 rows, 184 drugs", "after quality filtering"])
    arrow(ax, 3.7, 6.1, 4.35, 6.1)
    arrow(ax, 3.7, 4.1, 4.35, 5.0)

    box(ax, 8.1, 4.35, 3.1, 2.5, "Models",
        ["logistic regression", "random forest (300 trees)",
         "MLP (64, 32)", "",
         "predict pathway (16 classes)", "also big-3 target task"])
    arrow(ax, 7.45, 5.6, 8.1, 5.6)

    box(ax, 4.35, 1.35, 3.1, 1.5, "Validation",
        ["grouped 5-fold CV by drug", "test drugs never in training",
         "pooled out-of-fold metrics"], edge=TEAL, title_color=TEAL)
    arrow(ax, 3.7, 2.1, 4.35, 2.1)
    arrow(ax, 9.65, 4.35, 7.45, 2.4)

    box(ax, 8.1, 1.35, 3.1, 1.5, "Result",
        ["combined accuracy 0.475", "majority baseline 0.242",
         "confident mistakes = leads"], edge=TEAL, title_color=TEAL)
    arrow(ax, 7.45, 2.1, 8.1, 2.1)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ml_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data_preparation()
    ml_architecture()
    print(f"Wrote figures to {OUT_DIR}")
