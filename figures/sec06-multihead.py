"""Figure for course step 6.2.1: multi-head attention, top to bottom.

Usage: python figures/sec06-multihead.py OUT_DIR
Writes 01-several-views.multihead.png (1000 px wide; fonts are at least 32 px so that they stay readable when the
picture is shrunk to 343 px). Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

W, H, DPI = 1000, 960, 100
COLORS = ["#688cb5", "#f5963c", "#6db067", "#e87070", "#87c1bd", "#f0d257", "#bc8cae", "#ffabb4"]
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def text(x, y, s, px=34, **kw):
    ax.text(x, y, s, fontsize=px * 72 / DPI, ha="center", va="center", **kw)


def box(x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="#222", lw=2))


def arrow(y1, y2):
    ax.annotate("", xy=(500, y2), xytext=(500, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=2.5,
                                                                    mutation_scale=28, shrinkA=0, shrinkB=0))


box(60, 20, 880, 80, "#eeeeee")
text(500, 60, "вектор токена: 512 чисел", 36)
arrow(110, 170)
text(500, 200, "8 голов, у каждой свои Q, K, V по 64", 36)
for i, color in enumerate(COLORS):
    x, y = 60 + (i % 2) * 450, 240 + (i // 2) * 90
    box(x, y, 430, 74, color)
    text(x + 215, y + 37, f"голова {i + 1}", 34)
arrow(605, 660)
for i, color in enumerate(COLORS):
    box(60 + i * 110, 675, 110, 70, color)
    text(115 + i * 110, 710, "64", 32)
text(500, 778, "склейка: 8 × 64 = 512", 34)
arrow(805, 840)
box(380, 850, 240, 90, "#dbe6f4")
text(500, 895, "× $W_O$", 42)
text(815, 895, "выход: 512", 34)
ax.annotate("", xy=(675, 895), xytext=(625, 895), arrowprops=dict(arrowstyle="-|>", color="#444", lw=2.5,
                                                                 mutation_scale=28, shrinkA=0, shrinkB=0))
fig.savefig(OUT / "01-several-views.multihead.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("wrote", OUT / "01-several-views.multihead.png")
