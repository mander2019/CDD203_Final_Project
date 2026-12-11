"""Deck figures for the mechanism-classifier slides.

Four figures, one per slide, plain language, UCSF colors.
Outputs to results/mechanism/ (copied to the Mac after running here).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY = "#052049"
TEAL = "#058488"
ORANGE = "#F26D04"
BLUE = "#0071AD"
GREEN = "#6EA400"
LIGHT = "#E6E9ED"
GREY = "#6B7280"

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": "#9CA3AF",
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "text.color": NAVY,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(name, dpi=150)
    plt.close(fig)
    print("Wrote", name)


# ---------- 1. Flow diagram: drug -> cells -> genes -> model -> answer ----------
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2.6)
ax.axis("off")
boxes = [
    (0.2, "Drug", "188 drugs,\n4 doses"),
    (2.2, "Treated cells", "3 cell lines,\n571,530 cells"),
    (4.2, "200 genes", "genes that move\nthe most"),
    (6.2, "Model", "work backwards from\nexpression to\nidentify drug target(s)"),
    (8.2, "Pathway", "the broad process\nthe drug affects"),
]
for x, title, sub in boxes:
    box = FancyBboxPatch((x, 0.7), 1.6, 1.4, boxstyle="round,pad=0.08",
                         facecolor="white", edgecolor=NAVY, linewidth=1.4)
    ax.add_patch(box)
    ax.text(x + 0.8, 1.75, title, ha="center", va="center",
            fontsize=12, fontweight="bold", color=NAVY)
    ax.text(x + 0.8, 1.05, sub, ha="center", va="center",
            fontsize=9, color=GREY)
for x in [1.8, 3.8, 5.8, 7.8]:
    arr = FancyArrowPatch((x + 0.02, 1.4), (x + 0.38, 1.4),
                          arrowstyle="->", mutation_scale=18,
                          color=TEAL, linewidth=2)
    ax.add_patch(arr)
save(fig, "mechanism_flow.png")

# ---------- 2. Comparison: response vs structure vs both ----------
fig, ax = plt.subplots(figsize=(9, 4.6))
labels = ["Cells only\n(what the drug does)", "Drug only\n(what the drug looks like)",
          "Both together"]
acc = [0.398, 0.435, 0.475]
f1 = [0.214, 0.314, 0.319]
x = np.arange(3)
w = 0.36
b1 = ax.bar(x - w / 2, acc, w, color=TEAL, edgecolor=NAVY, linewidth=0.8,
            label="Accuracy")
b2 = ax.bar(x + w / 2, f1, w, color=BLUE, edgecolor=NAVY, linewidth=0.8,
            label="Balanced score (all classes counted equally)")
ax.axhline(0.242, color=ORANGE, linestyle="--", linewidth=1.4,
           label="Guessing the biggest group (0.24)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                f"{b.get_height():.2f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylabel("Score (0 to 1)", fontsize=11)
ax.set_ylim(0, 0.58)
ax.set_title("Reading a drug's job from cells, from structure, or both",
             fontsize=12)
ax.legend(fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=0.25)
save(fig, "mechanism_compare.png")

# ---------- 3. Big-3 + leave-one-target-out ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
# Left: big-3 accuracy
a1.bar([0, 1], [0.674, 0.803], width=0.55,
       color=[BLUE, TEAL], edgecolor=NAVY, linewidth=0.8)
for xi, v in zip([0, 1], [0.674, 0.803]):
    a1.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
            fontsize=12, fontweight="bold", color=NAVY)
a1.set_xticks([0, 1])
a1.set_xticklabels(["Cells only", "Both together"], fontsize=11)
a1.set_ylim(0, 1.0)
a1.set_ylabel("Accuracy", fontsize=11)
a1.set_title("Three targets:\nHDAC vs JAK vs Aurora", fontsize=12)
a1.grid(axis="y", alpha=0.25)
# Right: LOTO
a2.bar([0, 1, 2], [0.792, 0.068, 0.343], width=0.55,
       color=[TEAL, ORANGE, BLUE], edgecolor=NAVY, linewidth=0.8)
for xi, v in zip([0, 1, 2], [0.792, 0.068, 0.343]):
    a2.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
            fontsize=12, fontweight="bold", color=NAVY)
a2.set_xticks([0, 1, 2])
a2.set_xticklabels(["HDAC", "JAK", "Aurora"], fontsize=11)
a2.set_ylim(0, 1.0)
a2.set_title("New drugs, target never seen\nin training", fontsize=12)
a2.grid(axis="y", alpha=0.25)
save(fig, "mechanism_big3_loto.png")

# ---------- 4. Leads: the confident mistakes ----------
fig, ax = plt.subplots(figsize=(9, 4.4))
leads = [
    ("Obatoclax (MCF7)\nlabel: cell death  →  called: tyrosine kinase", 0.96),
    ("IOX2 (MCF7)\nlabel: HIF  →  called: epigenetic", 0.89),
    ("IOX2 (A549)\nlabel: HIF  →  called: epigenetic", 0.89),
    ("IOX2 (K562)\nlabel: HIF  →  called: epigenetic", 0.88),
    ("BMS-754807 (K562)\nlabel: tyrosine kinase  →  called: JAK/STAT", 0.86),
]
names = [n for n, _ in leads][::-1]
vals = [v for _, v in leads][::-1]
colors = [TEAL if "IOX2" in n else (ORANGE if "Obatoclax" in n else BLUE)
          for n in names]
y = np.arange(len(names))
ax.barh(y, vals, color=colors, edgecolor=NAVY, linewidth=0.8, height=0.62)
for yi, v in zip(y, vals):
    ax.text(v + 0.02, yi, f"{v:.2f}", va="center", ha="left",
            fontsize=11, fontweight="bold", color=NAVY)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=10)
ax.set_xlabel("How sure the model was (0 to 1)", fontsize=11)
ax.set_xlim(0, 1.08)
ax.set_title("Drugs the model confidently calls something else",
             fontsize=12)
ax.grid(axis="x", alpha=0.25)
save(fig, "mechanism_leads.png")
