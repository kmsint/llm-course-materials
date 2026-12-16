"""Figures for course lesson 3.4 «Обратное распространение ошибки».

Usage: python figures/sec03-backprop.py OUT_DIR
Writes:
- 02-graph.forward.png — the computational graph of L = (a·b + c)·d with a = 2, b = −3, c = 10, d = −2 and the values
  of the forward pass (e = −6, f = 4, L = −8);
- 05-chain-rule.backward.png — the same graph with ∂L/∂(node) under every value, the backward pass;
- 07-tanh.slopes.png — tanh with tangents at z = 0, 1, 2 and their slopes 1, 0.42, 0.07 (1 − tanh² z);
- 08-two-roads.graph.png — L = a·a with a = 3: two edges from a into ×, a gradient of 3 along each, 6 in total.
The numbers are the ones of the step texts. Student-facing labels are Russian.
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "mathtext.fontset": "dejavusans"})

INK, GREY, RED, BLUE = "#1D1D1F", "#8A8D96", "#D64541", "#2F6FDE"
LEAF, MID = "#EEF3FC", "#F5F6F8"

# Layout of L = (a·b + c)·d: value nodes are boxes, operations are circles.
VALUES = {"a": (0.0, 3.3), "b": (0.0, 1.9), "e": (2.7, 2.6), "c": (2.7, 0.9), "f": (5.4, 1.75), "d": (5.4, 0.05), "L": (8.1, 0.9)}
OPS = {"m1": (1.35, 2.6, "×"), "add": (4.05, 1.75, "+"), "m2": (6.75, 0.9, "×")}
EDGES = [("a", "m1"), ("b", "m1"), ("m1", "e"), ("e", "add"), ("c", "add"), ("add", "f"), ("f", "m2"), ("d", "m2"), ("m2", "L")]
FWD = {"a": 2, "b": -3, "c": 10, "d": -2, "e": -6, "f": 4, "L": -8}
GRAD = {"a": 6, "b": -4, "c": -2, "d": 4, "e": -2, "f": -2, "L": 1}
BW, BH, R = 1.05, 0.62, 0.3


def num(x):
    return str(x).replace("-", "−")


def pos(n):
    return VALUES[n] if n in VALUES else OPS[n][:2]


def edge_points(src, dst):
    (x0, y0), (x1, y1) = pos(src), pos(dst)
    sx = x0 + (BW / 2 if src in VALUES else R)
    ex = x1 - (BW / 2 if dst in VALUES else R)
    return (sx, y0), (ex, y1)


def graph(ax, show_grad):
    for src, dst in EDGES:
        p0, p1 = edge_points(src, dst)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, color=GREY, lw=1.6, shrinkA=0, shrinkB=0))
    for n, (x, y) in VALUES.items():
        leaf = n in "abcd"
        ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=LEAF if leaf else MID, ec=INK, lw=1.4))
        ax.text(x, y, f"{n} = {num(FWD[n])}", ha="center", va="center", fontsize=14, color=INK)
        if show_grad:
            ax.text(x, y - BH / 2 - 0.08, rf"$\partial L/\partial {n}$ = {num(GRAD[n])}", ha="center", va="top", fontsize=12.5,
                    color=RED, fontweight="bold")
    for x, y, sym in OPS.values():
        ax.add_patch(plt.Circle((x, y), R, fc="white", ec=INK, lw=1.4))
        ax.text(x, y, sym, ha="center", va="center", fontsize=17, color=INK)
    ax.set_xlim(-0.75, 8.85)
    ax.set_ylim(-0.75 if show_grad else -0.45, 3.85)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------- forward
fig, ax = plt.subplots(figsize=(10, 4.4))
graph(ax, show_grad=False)
ax.annotate("", xy=(8.4, 3.55), xytext=(3.4, 3.55), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2, mutation_scale=18))
ax.text(5.9, 3.72, "прямой проход: считаем значения слева направо", ha="center", fontsize=12, color=BLUE)
fig.savefig(OUT / "02-graph.forward.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- backward
fig, ax = plt.subplots(figsize=(10, 4.8))
graph(ax, show_grad=True)
ax.annotate("", xy=(3.4, 3.55), xytext=(8.4, 3.55), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2, mutation_scale=18))
ax.text(5.9, 3.72, "обратный проход: градиенты справа налево", ha="center", fontsize=12, color=RED)
fig.savefig(OUT / "05-chain-rule.backward.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- tanh slopes
fig, ax = plt.subplots(figsize=(9, 4.4))
zs = np.linspace(-3.2, 3.2, 400)
ax.plot(zs, np.tanh(zs), color=INK, lw=2.4)
ax.axhline(0, color="#d5d7dd", lw=1, zorder=0); ax.axvline(0, color="#d5d7dd", lw=1, zorder=0)
for z0, dx in [(0, 0.45), (1, 0.5), (2, 0.6)]:
    t, s = math.tanh(z0), 1 - math.tanh(z0) ** 2
    ax.plot([z0 - dx, z0 + dx], [t - dx * s, t + dx * s], "--", color=BLUE, lw=2)
    ax.plot([z0], [t], "o", color=RED, ms=8, zorder=5)
    label = f"наклон {s:.2f}".replace(".", ",") if z0 else "наклон 1"
    ax.text(z0 + (0.12 if z0 else 0.15), t - (0.32 if z0 < 2 else 0.25), label, fontsize=12, color=BLUE, ha="left")
ax.text(-3.1, 0.82, "у нуля tanh почти не сжимает:\nградиент проходит как есть", fontsize=11, color=GREY, va="center")
ax.text(3.15, -0.8, "на краях кривая почти плоская:\nградиент почти гаснет", fontsize=11, color=GREY, ha="right", va="center")
ax.set_xlabel("$z$")
ax.set_ylabel(r"$\tanh(z)$")
ax.set_ylim(-1.15, 1.15)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(OUT / "07-tanh.slopes.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- two roads: L = a·a
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.add_patch(FancyBboxPatch((0 - BW / 2, 1.0 - BH / 2), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.12", fc=LEAF, ec=INK, lw=1.4))
ax.text(0, 1.0, "a = 3", ha="center", va="center", fontsize=14)
ax.add_patch(plt.Circle((3.0, 1.0), R, fc="white", ec=INK, lw=1.4)); ax.text(3.0, 1.0, "×", ha="center", va="center", fontsize=17)
ax.add_patch(FancyBboxPatch((5.2 - BW / 2, 1.0 - BH / 2), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.12", fc=MID, ec=INK, lw=1.4))
ax.text(5.2, 1.0, "L = 9", ha="center", va="center", fontsize=14)
for rad, ty, lab in [(-0.35, 1.72, "дорога 1: вклад 3"), (0.35, 0.28, "дорога 2: вклад 3")]:
    ax.add_patch(FancyArrowPatch((BW / 2, 1.0), (3.0 - R, 1.0), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=14, color=GREY, lw=1.6))
    ax.text(2.0, ty, lab, ha="center", va="center", fontsize=12, color=RED)
ax.add_patch(FancyArrowPatch((3.0 + R, 1.0), (5.2 - BW / 2, 1.0), arrowstyle="-|>", mutation_scale=14, color=GREY, lw=1.6))
ax.text(0, 0.55, r"$\partial L/\partial a$" + "\n= 3 + 3 = 6", ha="center", va="top", fontsize=13, color=RED, fontweight="bold")
ax.set_xlim(-0.9, 6.0); ax.set_ylim(-0.35, 2.1); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(OUT / "08-two-roads.graph.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote 4 figures to", OUT)
