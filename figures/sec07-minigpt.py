"""Figure for course step 7.3.1 «Собираем GPT из знакомых деталей»: the mini-GPT, bottom to top.

Usage: python figures/sec07-minigpt.py OUT_DIR
Writes 01-assemble.scheme.png. 1000 px wide, fonts >= 32 px so labels stay readable on a phone.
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

W, H = 1000, 1440
INK, BLUE, GREY = "#222222", "#2F6FDE", "#7A7A7A"
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(y, text, color, x=130, w=640, h=84):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", fc=color, ec=INK, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=25, color=INK)


def up(y1, y2, x=450):
    ax.annotate("", xy=(x, y2), xytext=(x, y1), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=INK, mutation_scale=24, shrinkA=0, shrinkB=0))


def plus(y):
    ax.add_patch(Circle((450, y), 30, fc="white", ec=INK, lw=2.5))
    ax.text(450, y + 1, "+", ha="center", va="center", fontsize=30)


def skip(y_from, y_to):
    ax.plot([450, 830, 830], [y_from, y_from, y_to], color=BLUE, lw=3)
    ax.annotate("", xy=(480, y_to), xytext=(830, y_to), arrowprops=dict(arrowstyle="-|>", lw=3, color=BLUE, mutation_scale=24, shrinkA=0, shrinkB=0))


# the frame of one block
ax.add_patch(FancyBboxPatch((60, 330), 880, 690, boxstyle="round,pad=0,rounding_size=24", fc="#f4f6fa", ec=GREY, lw=2, ls="--"))
ax.text(90, 985, "блок × N", ha="left", va="center", fontsize=25, color=GREY, fontweight="bold")

box(20, "токены (номера)", "#eeeeee"); up(104, 140)
box(140, "эмбеддинги токенов\n+ эмбеддинги позиций", "#dce6f2", h=130); up(270, 385)

box(385, "LayerNorm", "#ffffff"); up(469, 505)
box(505, "причинное внимание", "#fde6d2"); up(589, 620)
plus(650); skip(355, 650); up(680, 735)
box(735, "LayerNorm", "#ffffff"); up(819, 855)
box(855, "FFN", "#ddefd9", h=70); up(925, 945)
plus(975); skip(708, 975); up(1005, 1060)
ax.text(880, 500, "поток идёт в обход", ha="center", va="center", rotation=90, fontsize=23, color=BLUE)

box(1060, "последний LayerNorm", "#ffffff"); up(1144, 1180)
box(1180, "выходной слой + softmax", "#dce6f2"); up(1264, 1310)
box(1310, "вероятности\nследующего токена", "#eeeeee", h=110)

fig.savefig(OUT / "01-assemble.scheme.png", dpi=100, facecolor="white")
print("wrote", OUT / "01-assemble.scheme.png")
