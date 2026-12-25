"""Figures for course step 3.3.1 «Искусственный нейрон».

Usage: python figures/sec03-neuron.py OUT_DIR
Writes 01-neuron.neuron.png (schematic of one neuron) and 01-neuron.activations.png (tanh and ReLU).
Student-facing labels are Russian. Notation follows the step: inputs x_1..x_n, weights w_i, bias b,
weighted sum z, activation f, output y = f(z).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "mathtext.fontset": "dejavusans"})

INK = "#222222"
BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
GREY = "#7A7A7A"
LIGHT = {"blue": "#DCE6F2", "orange": "#FDE6D2", "green": "#DDEFD9", "grey": "#EEEEEE"}


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def neuron():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(-0.6, 11.4)
    ax.set_ylim(-1.35, 4.3)
    ax.set_aspect("equal")
    ax.axis("off")

    # inputs
    ys = [3.2, 2.1, 0.0]
    names = ["$x_1$", "$x_2$", "$x_n$"]
    weights = ["$w_1$", "$w_2$", "$w_n$"]
    sx, sy, sr = 4.6, 1.6, 0.85  # summation circle
    for y, n, w in zip(ys, names, weights):
        ax.add_patch(Circle((0.5, y), 0.42, fc=LIGHT["blue"], ec=BLUE, lw=1.5))
        ax.text(0.5, y, n, ha="center", va="center", fontsize=15)
        # arrow from input to the sum circle, ending on its rim
        dx, dy = sx - 0.92, sy - y
        d = np.hypot(dx, dy)
        arrow(ax, 0.92, y, sx - sr * dx / d, sy - sr * dy / d, color=BLUE)
        # weight label at 30 % of the way, nudged off the line
        mx, my = 0.92 + 0.3 * dx, y + 0.3 * dy
        ax.text(mx, my + 0.28, w, ha="center", va="center", fontsize=14, color=BLUE,
                bbox=dict(fc="white", ec="none", pad=1))
    ax.text(0.5, 1.12, "⋮", ha="center", va="center", fontsize=18, color=BLUE)

    # weighted sum + bias
    ax.add_patch(Circle((sx, sy), sr, fc=LIGHT["orange"], ec=ORANGE, lw=1.8))
    ax.text(sx, sy, "Σ", ha="center", va="center", fontsize=26, color=INK)
    ax.text(sx, -0.55, "$b$", ha="center", va="center", fontsize=15, color=ORANGE)
    arrow(ax, sx, -0.32, sx, sy - sr, color=ORANGE)

    # z → activation
    fx, fw, fh = 7.6, 1.6, 1.3
    arrow(ax, sx + sr, sy, fx - fw / 2, sy)
    ax.text((sx + sr + fx - fw / 2) / 2, sy + 0.3, "$z$", ha="center", va="center", fontsize=15)
    ax.add_patch(FancyBboxPatch((fx - fw / 2, sy - fh / 2), fw, fh, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=LIGHT["green"], ec=GREEN, lw=1.8))
    # tiny tanh-like curve inside the box as a pictogram
    t = np.linspace(-1, 1, 60)
    ax.plot(fx + 0.55 * t, sy + 0.38 * np.tanh(3 * t), color=GREEN, lw=2.2)
    ax.text(fx, sy - fh / 2 - 0.3, "$f$", ha="center", va="center", fontsize=15, color=GREEN)

    # output
    arrow(ax, fx + fw / 2, sy, 10.0, sy)
    ax.text(10.15, sy, "$y = f(z)$", ha="left", va="center", fontsize=15)

    # captions
    cap = dict(ha="center", va="center", fontsize=11.5, color=GREY)
    ax.text(0.5, 4.0, "входы", **cap)
    ax.text(2.45, 3.95, "веса — параметры", **cap)
    ax.text(sx, 2.95, "сумма\nплюс смещение", **cap)
    ax.text(sx, -1.05, "смещение — тоже параметр", **cap)
    ax.text(fx, 2.85, "функция\nактивации", **cap)
    ax.text(10.75, 2.2, "выход", **cap)
    ax.text(5.6, -0.25, "$z = w_1x_1 + w_2x_2 + \\dots + w_nx_n + b$", ha="left", va="center", fontsize=13, color=INK)
    save(fig, "01-neuron.neuron.png")


def activations():
    z = np.linspace(-4, 4, 400)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    specs = [
        ("$\\tanh(z)$", np.tanh(z), BLUE, (-1.5, 1.5), "сжимает любое число\nв промежуток от −1 до 1", (0.35, -0.3)),
        ("$\\mathrm{ReLU}(z) = \\max(0,\\, z)$", np.maximum(0, z), ORANGE, (-1.5, 4.2), "отрицательные числа → 0,\nположительные — как есть", (-3.85, 3.6)),
    ]
    for ax, (title, y, col, ylim, note, at) in zip(axes, specs):
        ax.axhline(0, color="#BBBBBB", lw=1)
        ax.axvline(0, color="#BBBBBB", lw=1)
        ax.plot(z, y, color=col, lw=2.8)
        ax.set_xlim(-4, 4)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("$z$", fontsize=13)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_yticks([t for t in range(-1, int(ylim[1]) + 1)])
        ax.set_yticklabels([str(t).replace("-", "−") for t in range(-1, int(ylim[1]) + 1)])
        ax.set_xticks(range(-4, 5, 2))
        ax.set_xticklabels([str(t).replace("-", "−") for t in range(-4, 5, 2)])
        ax.text(*at, note, ha="left", va="top", fontsize=11, color=GREY, bbox=dict(fc="white", ec="none", pad=1))
    axes[0].axhline(1, color=BLUE, lw=1, ls="--", alpha=0.6)
    axes[0].axhline(-1, color=BLUE, lw=1, ls="--", alpha=0.6)
    fig.tight_layout(w_pad=3)
    save(fig, "01-neuron.activations.png")


neuron()
activations()
