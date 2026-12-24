"""Figure for course step 3.5.1: the architecture of our character-level Bengio model, top to bottom.

Usage: python figures/sec03-bengio-arch.py OUT_DIR
Writes 01-bengio-idea.arch.png (1000 px wide, readable at 343 px). Sizes are those of notebooks/02c-neural-lm.ipynb:
84 characters, embeddings of 16 numbers, a window of 3 characters, 128 hidden neurons. Labels are Russian.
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

BLUE, GREY, LIGHT = "#1F77B4", "#555555", "#EAF2FB"
BOXES = [
    "3 предыдущих символа",
    "таблица эмбеддингов E\n84 × 16",
    "склейка векторов",
    "скрытый слой\n128 нейронов, tanh",
    "выходной слой\n84 нейрона",
    "softmax",
    "следующий символ",
]
ARROWS = ["3 номера", "3 вектора по 16 чисел", "48 чисел", "128 чисел", "84 логита", "84 вероятности"]

H, GAP = 0.95, 0.85
total = len(BOXES) * H + len(ARROWS) * GAP
fig = plt.figure(figsize=(5, total * 0.66), dpi=200)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 10)
ax.set_ylim(-0.15, total + 0.15)
ax.axis("off")
y = total
for i, label in enumerate(BOXES):
    ax.add_patch(FancyBboxPatch((0.8, y - H), 8.4, H, boxstyle="round,pad=0,rounding_size=0.2", fc=LIGHT, ec=BLUE, lw=1.6))
    ax.text(5, y - H / 2, label, ha="center", va="center", fontsize=13, linespacing=1.25)
    y -= H
    if i < len(ARROWS):
        ax.annotate("", xy=(2.6, y - GAP), xytext=(2.6, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.8, mutation_scale=15))
        ax.text(3.0, y - GAP / 2, ARROWS[i], ha="left", va="center", fontsize=12.5, color=GREY)
        y -= GAP
fig.savefig(OUT / "01-bengio-idea.arch.png", dpi=200, facecolor="white")
plt.close(fig)
print("wrote", OUT / "01-bengio-idea.arch.png")
