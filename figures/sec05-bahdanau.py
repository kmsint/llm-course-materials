"""Figure for course step 5.1.1: Bahdanau attention while the decoder writes one word.

Usage: python figures/sec05-bahdanau.py OUT_DIR
Writes 01-translator-looks.attention.png (1000 px wide; fonts are at least 32 px so that they stay readable when
the picture is shrunk to 343 px). Line width shows the weight; the weights are illustrative (the row "love" of
the alignment table in step 5.1.2) and are not printed, so no quiz value is given away. Labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

W, H, DPI = 1000, 1120, 100
BLUE, GREEN, ORANGE = "#2F6FDE", "#2E9E5B", "#D97706"
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def text(x, y, s, px=34, ha="center", **kw):
    ax.text(x, y, s, fontsize=px * 72 / DPI, ha=ha, va="center", **kw)


def box(x, y, w, h, face, edge):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=16",
                                fc=face, ec=edge, lw=2.5))


def arrow(x1, y1, x2, y2, color="#444", lw=2.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                                                  mutation_scale=26, shrinkA=0, shrinkB=0))


xs = (120, 320, 520, 720)
text(420, 34, "Энкодер читает оригинал", 36, color=BLUE, fontweight="bold")
for i, (x, word) in enumerate(zip(xs, ("я", "тебя", "очень", "люблю")), 1):
    text(x, 100, word, 38)
    box(x, 180, 150, 80, "#e3ecfb", BLUE)
    text(x, 180, f"$h_{i}$", 42)
    arrow(x, 220, x, 325)
    box(x, 365, 150, 76, "#f1f2f5", "#8A8D96")
    text(x, 365, f"$e_{i}$", 42)

text(420, 275, "1. оценки", 34, color="#555", bbox=dict(fc="white", ec="none", pad=4))
text(420, 438, "2. softmax → веса", 34, color="#555")
for i, (x, lw) in enumerate(zip(xs, (3, 5, 5, 26)), 1):
    text(x, 500, rf"$\alpha_{i}$", 42)
    arrow(x, 535, 420 + (x - 420) * 0.22, 700, ORANGE, lw)

box(420, 750, 520, 90, "#fff1cf", "#c98a00")
text(420, 750, r"3. смесь: контекст $c$", 36, fontweight="bold")
arrow(420, 795, 420, 880)

box(420, 930, 520, 100, "#e0f2e6", GREEN)
text(420, 930, "Декодер", 38, fontweight="bold")
arrow(420, 980, 420, 1040)
text(420, 1080, "love", 44, fontweight="bold")

# The previous decoder state goes back up to the scores.
ax.plot([680, 900, 900], [930, 930, 365], color=GREEN, lw=3, ls="--")
arrow(900, 365, 800, 365, GREEN, 3)
text(945, 640, r"состояние декодера $s_{t-1}$", 34, color="#1e7a44", rotation=90)
fig.savefig(OUT / "01-translator-looks.attention.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("wrote", OUT / "01-translator-looks.attention.png")
