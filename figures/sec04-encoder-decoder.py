"""Figure for course step 4.5.1: the seq2seq encoder-decoder scheme, stacked for a phone.

Usage: python figures/sec04-encoder-decoder.py OUT_DIR
Writes 01-encoder-decoder.scheme.png (1000 px wide; fonts are at least 32 px so that they stay readable when the
picture is shrunk to 343 px). Student-facing labels are Russian.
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

W, H, DPI = 1000, 800, 100
BLUE, GREEN, GREY = "#2F6FDE", "#2E9E5B", "#8A8D96"
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def text(x, y, s, px=34, **kw):
    ax.text(x, y, s, fontsize=px * 72 / DPI, ha="center", va="center", **kw)


def box(x, y, w, h, face, edge):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=16",
                                fc=face, ec=edge, lw=2.5))


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=2.5,
                                                                  mutation_scale=26, shrinkA=0, shrinkB=0))


text(500, 36, "Энкодер читает", 38, color=BLUE, fontweight="bold")
xs = (220, 500, 780)
for i, (x, word) in enumerate(zip(xs, ("я", "тебя", "люблю"))):
    text(x, 105, word, 40)
    arrow(x, 135, x, 180)
    box(x, 220, 170, 80, "#e3ecfb", BLUE)
    text(x, 220, "RNN", 32)
    if i:
        arrow(x - 195, 220, x - 85, 220)

arrow(780, 260, 780, 345)
arrow(780, 345, 650, 385)
box(500, 385, 300, 90, "#fff1cf", "#c98a00")
text(500, 385, "один вектор", 36, fontweight="bold")
arrow(350, 385, 130, 470)
arrow(130, 470, 130, 540)

xs = (130, 377, 624, 871)
for i, (x, word) in enumerate(zip(xs, ("I", "love", "you", "⟨конец⟩"))):
    box(x, 580, 160, 80, "#e0f2e6", GREEN)
    text(x, 580, "RNN", 32)
    arrow(x, 620, x, 668)
    text(x, 705, word, 38)
    if i:
        arrow(x - 167, 580, x - 80, 580)

text(500, 768, "Декодер пишет перевод", 38, color="#1e7a44", fontweight="bold")
fig.savefig(OUT / "01-encoder-decoder.scheme.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("wrote", OUT / "01-encoder-decoder.scheme.png")
