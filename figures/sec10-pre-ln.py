"""Figure for course step 10.1.2 «Post-LN и Pre-LN»: one sub-layer with both placements of the normalisation.

Usage: python figures/sec10-pre-ln.py OUT_DIR
Writes 02-post-vs-pre.blocks.png, two panels stacked vertically (fonts of 32 px and more in a 1000 px image, so
the figure stays readable on a phone). The thick horizontal line is the residual highway: in Post-LN the
LayerNorm sits on it, in Pre-LN it stays clean. Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans"})

BLUE, RED, INK = "#2F6FDE", "#D64541", "#333333"
FONT = 25  # pt at dpi 100 = 35 px


def box(ax, cx, cy, width, label, color):
    ax.add_patch(FancyBboxPatch((cx - width / 2, cy - 36), width, 72, boxstyle="round,pad=0,rounding_size=14",
                                fc="white", ec=color, lw=3, zorder=3))
    ax.text(cx, cy, label, ha="center", va="center", fontsize=FONT, color=INK, zorder=4)


def plus(ax, cx, cy):
    ax.add_patch(Circle((cx, cy), 28, fc="white", ec=INK, lw=3, zorder=3))
    ax.text(cx, cy - 2, "+", ha="center", va="center", fontsize=FONT + 6, zorder=4)


def arrow(ax, points, color=INK, lw=3):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, zorder=1)
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=28, shrinkA=0, shrinkB=0))


def panel(ax, title):
    ax.set_xlim(0, 1000)
    ax.set_ylim(350, 0)
    ax.axis("off")
    ax.text(500, 30, title, ha="center", va="center", fontsize=FONT + 2, fontweight="bold")
    ax.text(30, 250, "x", ha="center", va="center", fontsize=FONT + 4, style="italic")


fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7.0), dpi=100)

panel(a, "Post-LN (2017): нормализация после")
arrow(a, [(55, 250), (552, 250)], BLUE, 7)
arrow(a, [(120, 250), (120, 130), (210, 130)])
box(a, 355, 130, 290, "подблок", INK)
arrow(a, [(500, 130), (580, 130), (580, 222)])
plus(a, 580, 250)
arrow(a, [(608, 250), (660, 250)], BLUE, 7)
box(a, 782, 250, 244, "LayerNorm", RED)
arrow(a, [(904, 250), (985, 250)], BLUE, 7)
a.text(500, 325, "магистраль идёт через LayerNorm", ha="center", va="center", fontsize=FONT, color=RED)

panel(b, "Pre-LN: нормализация на входе")
arrow(b, [(55, 250), (812, 250)], BLUE, 7)
arrow(b, [(120, 250), (120, 130), (170, 130)])
box(b, 298, 130, 256, "LayerNorm", RED)
arrow(b, [(426, 130), (490, 130)])
box(b, 620, 130, 260, "подблок", INK)
arrow(b, [(750, 130), (840, 130), (840, 222)])
plus(b, 840, 250)
arrow(b, [(868, 250), (985, 250)], BLUE, 7)
b.text(500, 325, "магистраль идёт без изменений", ha="center", va="center", fontsize=FONT, color=BLUE)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0)
fig.add_artist(plt.Line2D([0.02, 0.98], [0.5, 0.5], color="#cccccc", lw=2))
fig.savefig(OUT / "02-post-vs-pre.blocks.png", dpi=100, facecolor="white")
print("wrote", OUT / "02-post-vs-pre.blocks.png")
