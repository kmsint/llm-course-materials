"""Figure for course step 5.4.2: matrix sizes in self-attention, top to bottom.

Usage: python figures/sec05-shapes.py OUT_DIR
Writes 02-matrix-form.shapes.png (1000 px wide; fonts are at least 32 px so that they stay readable when the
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

W, H, DPI = 1000, 1340, 100
BLUE, ORANGE, GREEN, GREY = "#dbe6f4", "#fde5d2", "#ddefd9", "#eeeeee"
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def text(x, y, s, px=34, ha="center", **kw):
    ax.text(x, y, s, fontsize=px * 72 / DPI, ha=ha, va="center", **kw)


def matrix(x, y, w, h, color, name, size, px=44):
    """A box with its top at y, the name inside and the size under it."""
    ax.add_patch(Rectangle((x - w / 2, y), w, h, fc=color, ec="#222", lw=2.5))
    text(x, y + h / 2, name, px)
    text(x, y + h + 32, size, 34, color="#555")


def arrow(y1, y2, label):
    ax.annotate("", xy=(500, y2), xytext=(500, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=2.5,
                                                                    mutation_scale=28, shrinkA=0, shrinkB=0))
    text(530, (y1 + y2) / 2, label, 34, ha="left")


matrix(500, 20, 150, 150, GREY, "$X$", "n × d")
arrow(232, 312, r"× $W_Q$, $W_K$, $W_V$")
for x, color, name in ((250, BLUE, "$Q$"), (500, ORANGE, "$K$"), (750, GREEN, "$V$")):
    matrix(x, 325, 150, 150, color, name, "n × d")
arrow(540, 610, "")
matrix(500, 625, 380, 200, BLUE, r"$Q K^\top / \sqrt{d}$", "n × n")
arrow(890, 970, "softmax по строкам")
matrix(250, 985, 250, 200, ORANGE, "веса", "n × n", 38)
text(455, 1085, "×", 54)
matrix(560, 1010, 130, 150, GREEN, "$V$", "n × d")
text(685, 1085, "=", 54)
matrix(830, 1010, 200, 150, GREY, "выход", "n × d", 38)
text(500, 1290, "в каждой строке весов сумма 1", 34)
fig.savefig(OUT / "02-matrix-form.shapes.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("wrote", OUT / "02-matrix-form.shapes.png")
