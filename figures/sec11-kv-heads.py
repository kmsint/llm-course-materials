"""Figure for course step 11.3.2 «MQA, GQA, MLA»: how query heads share key/value pairs.

Usage: python figures/sec11-kv-heads.py OUT_DIR
Writes 02-mqa-gqa-mla.heads.png: MHA, GQA and MQA with four query heads, stacked vertically, 1000 px wide with
fonts of 32 px and more. Orange boxes are what the KV cache stores. Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans"})

BLUE, ORANGE, INK = "#2F6FDE", "#D9730D", "#333333"
FONT = 25  # pt at dpi 100 = 35 px
XS = [140, 380, 620, 860]  # centres of the four query heads
PANELS = [("MHA: у каждой головы своя пара", 4), ("GQA: пара на группу голов", 2), ("MQA: одна пара на все", 1)]


def box(ax, x0, y0, width, label, color, fill):
    ax.add_patch(FancyBboxPatch((x0, y0), width, 66, boxstyle="round,pad=0,rounding_size=12",
                                fc=fill, ec=color, lw=3, zorder=3))
    ax.text(x0 + width / 2, y0 + 33, label, ha="center", va="center", fontsize=FONT, color=INK, zorder=4)


fig, axes = plt.subplots(3, 1, figsize=(10, 9.3), dpi=100)
for ax, (title, pairs) in zip(axes, PANELS):
    ax.set_xlim(0, 1000)
    ax.set_ylim(310, 0)
    ax.axis("off")
    ax.text(500, 34, title, ha="center", va="center", fontsize=FONT + 1, fontweight="bold")
    size = 4 // pairs
    for i, x in enumerate(XS):
        box(ax, x - 80, 76, 160, f"Q{i + 1}", BLUE, "#e7effc")
    for p in range(pairs):
        group = XS[p * size:(p + 1) * size]
        centre = sum(group) / len(group)
        width = 190 if pairs == 4 else (400 if pairs == 2 else 880)
        box(ax, centre - width / 2, 216, width, "K, V", ORANGE, "#fdeeda")
        for x in group:
            ax.plot([x, x], [142, 216], color=INK, lw=3, zorder=1)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0)
for y in (1 / 3, 2 / 3):
    fig.add_artist(plt.Line2D([0.02, 0.98], [y, y], color="#cccccc", lw=2))
fig.savefig(OUT / "02-mqa-gqa-mla.heads.png", dpi=100, facecolor="white")
print("wrote", OUT / "02-mqa-gqa-mla.heads.png")
