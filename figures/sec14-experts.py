"""Figure for course step 14.4 «Мельче и больше: дробные эксперты».

Usage: python figures/sec14-experts.py OUT_DIR
Writes 01-fine-grained.experts.png: the same budget of one MoE layer as 8 wide experts (2 work) and as
64 experts 8 times narrower (16 work). 1000 px wide, fonts >= 32 px, so labels stay readable at 343 px.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans"})

BLUE, IDLE, INK, GREY = "#2F6FDE", "#DCDEE5", "#1F2330", "#5A5E69"
W, H = 1000, 640
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def text(x, y, s, size=26, color=INK, weight="normal"):
    ax.text(x, y, s, fontsize=size, color=color, va="center", ha="left", fontweight=weight)


def bars(y, n, active, height):
    left, total, gap = 40, 920, 12 if n == 8 else 4
    w = (total - gap * (n - 1)) / n
    for i in range(n):
        ax.add_patch(Rectangle((left + i * (w + gap), y), w, height, color=BLUE if i in active else IDLE, lw=0))


text(40, 40, "8 широких экспертов", 30, weight="bold")
text(40, 90, "на токен работают 2", 26, BLUE)
bars(125, 8, {1, 5}, 130)

text(40, 330, "64 узких (в 8 раз уже)", 30, weight="bold")
text(40, 380, "на токен работают 16", 26, BLUE)
bars(415, 64, {2, 5, 9, 13, 14, 19, 23, 28, 34, 37, 41, 46, 50, 53, 58, 62}, 130)

text(40, 600, "Синей площади — поровну: работа та же", 25, GREY)
fig.savefig(OUT / "01-fine-grained.experts.png", dpi=100, facecolor="white")
print("wrote", OUT / "01-fine-grained.experts.png")
