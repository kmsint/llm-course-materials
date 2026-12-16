"""Figure for course step 3.3.5 «XOR: где один нейрон бессилен».

Usage: python figures/sec03-xor.py OUT_DIR
Writes 05-xor.lines.png, two panels on the input plane (x1, x2):
- left: the four XOR points and three tries of a single line; each leaves a point on the wrong side;
- right: two lines, x1 + x2 = 0.5 (the OR neuron) and x1 + x2 = 1.5 (the NAND neuron); XOR = 1 exactly in the
  strip between them, which is what the third (AND) neuron reads. Same weights as the step text and the
  neuron-gates demo. Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})

GREEN, RED, BLUE, GREY = "#2E9E5B", "#D64541", "#2F6FDE", "#8A8D96"
L, R = -0.6, 1.6
XOR = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}


def base(ax, title):
    ax.set_xlim(L, R); ax.set_ylim(L, R); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$", rotation=0, labelpad=10)
    ax.axhline(0, color="#d5d7dd", lw=1, zorder=0); ax.axvline(0, color="#d5d7dd", lw=1, zorder=0)
    ax.set_title(title, fontsize=13)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def points(ax):
    for (x1, x2), y in XOR.items():
        ax.scatter([x1], [x2], s=420, color=GREEN if y else RED, zorder=5)
        ax.text(x1, x2, str(y), color="white", ha="center", va="center", fontsize=13, fontweight="bold", zorder=6)


xs = np.linspace(L, R, 2)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2))

X1, X2 = np.meshgrid(np.linspace(L, R, 300), np.linspace(L, R, 300))

base(a, "Одна прямая: одна точка не на своей стороне")
# One try, the OR line x1 + x2 = 0.5: «1» above it. It gets (1, 1) wrong; any other line gets something wrong too.
a.contourf(X1, X2, ((X1 + X2 - 0.5) > 0).astype(float), levels=[-0.5, 0.5, 1.5], colors=["#f6dedd", "#d9efe1"], zorder=0)
a.plot(xs, 0.5 - xs, "--", color=BLUE, lw=2)
points(a)
a.scatter([1], [1], s=900, facecolors="none", edgecolors="black", linewidths=2, zorder=7)
a.text(1.0, 1.32, "ошибка: здесь нужен 0", ha="center", fontsize=10)
a.text(-0.55, -0.45, "сколько ни крутите веса,\nбольше 3 из 4 не выйдет", ha="left", va="center", fontsize=11, color="#555")

base(b, "Две прямые: единицы — в полосе между ними")
strip = ((X1 + X2 - 0.5) > 0) & ((-X1 - X2 + 1.5) > 0)
b.contourf(X1, X2, strip.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#f6dedd", "#d9efe1"], zorder=0)
b.plot(xs, 0.5 - xs, "--", color=BLUE, lw=2)
b.plot(xs, 1.5 - xs, "--", color=BLUE, lw=2)
b.text(-0.15, -0.45, "нейрон «ИЛИ»: 1 выше\nнижней прямой", fontsize=10, color=BLUE, ha="center", va="center")
b.text(1.1, 1.45, "нейрон «НЕ-И»: 1 ниже\nверхней прямой", fontsize=10, color=BLUE, ha="center", va="center")
points(b)
b.text(0.5, 0.5, "«И» от двух\nответов: 1\nв полосе", ha="center", va="center", fontsize=10, color="#555")

fig.tight_layout()
fig.savefig(OUT / "05-xor.lines.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", OUT / "05-xor.lines.png")
