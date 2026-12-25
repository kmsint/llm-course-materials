"""Figure for course step 3.2.5 «Много параметров: градиент».

Usage: python figures/sec03-loss-surface.py OUT_DIR
Writes 05-gradient.surface.png: a toy loss of two parameters, f(w1, w2) = (w1 − 3)² + 2(w2 − 1)²,
as a 3D surface and, below it, as a top-down contour map (stacked for phones). It extends the step's one-parameter parabola
f(w) = (w − 3)² to two parameters; the minimum is at (3, 1). Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "mathtext.fontset": "dejavusans",
                     "axes.formatter.use_locale": False})

ORANGE = "#E4572E"
GREY = "#7A7A7A"


def f(w1, w2):
    return (w1 - 3) ** 2 + 2 * (w2 - 1) ** 2


def minus(ticks):
    return [str(t).replace("-", "−") for t in ticks]


def surface():
    w1 = np.linspace(-1, 7, 121)
    w2 = np.linspace(-2, 4, 121)
    W1, W2 = np.meshgrid(w1, w2)
    Z = f(W1, W2)
    fig = plt.figure(figsize=(5, 9.6))

    ax = fig.add_subplot(2, 1, 1, projection="3d")
    ax.plot_surface(W1, W2, Z, cmap="viridis", alpha=0.85, linewidth=0, antialiased=True, rstride=3, cstride=3)
    ax.set_xlabel("$w_1$", labelpad=4)
    ax.set_ylabel("$w_2$", labelpad=4)
    ax.set_zlabel("потери", labelpad=6)
    ax.set_xticks(range(-1, 8, 2)); ax.set_xticklabels(minus(range(-1, 8, 2)))
    ax.set_yticks(range(-2, 5, 2)); ax.set_yticklabels(minus(range(-2, 5, 2)))
    ax.view_init(elev=28, azim=-58)
    ax.set_title("Рельеф потерь: высота — потери", fontsize=13)

    ax2 = fig.add_subplot(2, 1, 2)
    cs = ax2.contourf(W1, W2, Z, levels=14, cmap="viridis", alpha=0.85)
    ax2.contour(W1, W2, Z, levels=14, colors="white", linewidths=0.6, alpha=0.7)
    ax2.plot([3], [1], "o", color=ORANGE, ms=8)
    ax2.annotate("дно", (3, 1), xytext=(3.4, 1.5), color="white", fontsize=12)
    ax2.plot([5.5], [3], "o", color="white", ms=7, mec="#333333")
    ax2.annotate("одна пара\nпараметров", (5.5, 3), xytext=(4.9, 2.55), color="white", fontsize=12.5,
                 ha="right", va="center", arrowprops=dict(arrowstyle="-", color="white", lw=1))
    ax2.set_xlabel("$w_1$")
    ax2.set_ylabel("$w_2$")
    ax2.set_xticks(range(-1, 8, 2)); ax2.set_xticklabels(minus(range(-1, 8, 2)))
    ax2.set_yticks(range(-2, 5, 2)); ax2.set_yticklabels(minus(range(-2, 5, 2)))
    ax2.set_aspect("equal")
    ax2.set_title("Вид сверху: линии равных потерь", fontsize=13)
    fig.colorbar(cs, ax=ax2, shrink=0.85, label="потери")

    fig.tight_layout()
    fig.savefig(OUT / "05-gradient.surface.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "05-gradient.surface.png")


surface()
