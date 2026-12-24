"""Figure for course step 10.3.1 «Вентиль в FFN»: the two branches of SwiGLU.

Usage: python figures/sec10-swiglu.py OUT_DIR
Writes 01-gates-in-ffn.branches.png: a top-to-bottom scheme of w2(silu(w1(x)) * w3(x)), 1000 px wide with
fonts of 32 px and more. Student-facing labels are Russian.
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

BLUE, ORANGE, INK = "#2F6FDE", "#D9730D", "#333333"
FONT = 25  # pt at dpi 100 = 35 px


def box(ax, cx, cy, width, label, color):
    ax.add_patch(FancyBboxPatch((cx - width / 2, cy - 36), width, 72, boxstyle="round,pad=0,rounding_size=14",
                                fc="white", ec=color, lw=3, zorder=3))
    ax.text(cx, cy, label, ha="center", va="center", fontsize=FONT, color=INK, zorder=4)


def arrow(ax, points, color=INK):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=3, zorder=1)
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3, mutation_scale=28, shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(10, 7.0), dpi=100)
ax.set_xlim(0, 1000)
ax.set_ylim(700, 0)
ax.axis("off")

ax.text(500, 40, "x", ha="center", va="center", fontsize=FONT + 6, style="italic")
arrow(ax, [(470, 40), (260, 40), (260, 114)], ORANGE)
arrow(ax, [(530, 40), (740, 40), (740, 114)], BLUE)
box(ax, 260, 150, 200, "W₁ x", ORANGE)
box(ax, 740, 150, 200, "W₃ x", BLUE)
arrow(ax, [(260, 186), (260, 264)], ORANGE)
box(ax, 260, 300, 200, "SiLU", ORANGE)
ax.text(260, 385, "вентиль:\nсколько пропустить", ha="center", va="center", fontsize=FONT, color=ORANGE)
ax.text(740, 300, "значения", ha="center", va="center", fontsize=FONT, color=BLUE,
        bbox=dict(fc="white", ec="none", pad=6), zorder=3)
arrow(ax, [(260, 440), (260, 480), (464, 480)], ORANGE)
arrow(ax, [(740, 186), (740, 480), (536, 480)], BLUE)
ax.add_patch(Circle((500, 480), 34, fc="white", ec=INK, lw=3, zorder=3))
ax.add_patch(Circle((500, 480), 6, fc=INK, ec=INK, zorder=4))
ax.text(690, 540, "поэлементно", ha="center", va="center", fontsize=FONT - 1, color=INK)
arrow(ax, [(500, 514), (500, 560)])
box(ax, 500, 596, 200, "W₂", INK)
arrow(ax, [(500, 632), (500, 690)])

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(OUT / "01-gates-in-ffn.branches.png", dpi=100, facecolor="white")
print("wrote", OUT / "01-gates-in-ffn.branches.png")
