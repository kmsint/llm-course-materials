"""Figure for course step 8.2.2 «Импульс и Adam»: SGD, momentum and Adam in a narrow ravine.

Usage: python figures/sec08-ravine.py OUT_DIR
Writes 02-adam.ravine.png. Same function, start, steps and settings as section 1 of notebooks/07a.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 24})


def grad(p):
    return np.array([p[0], 100 * p[1]])


def run(kind, steps=60):
    p, m, v = np.array([-9.0, 1.0]), np.zeros(2), np.zeros(2)
    path = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(p)
        if kind == "SGD":
            p = p - 0.018 * g
        elif kind == "Импульс":
            m = 0.9 * m + g
            p = p - 0.005 * m
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            p = p - 0.5 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        path.append(p.copy())
    return np.array(path)


xs, ys = np.meshgrid(np.linspace(-10, 3, 300), np.linspace(-1.5, 1.5, 300))
fig, axes = plt.subplots(3, 1, figsize=(10, 11), dpi=100, sharex=True)
for ax, kind, color in zip(axes, ["SGD", "Импульс", "Adam"], ["#4C78A8", "#F58518", "#54A24B"]):
    path = run(kind)
    ax.contour(xs, ys, 0.5 * xs ** 2 + 50 * ys ** 2, levels=[0.5, 3, 10, 20, 35, 55, 80], colors="#cccccc")
    ax.plot(path[:, 0], path[:, 1], "o-", ms=6, lw=2, color=color)
    ax.plot(0, 0, "*", ms=24, color="#D64541", zorder=5)
    ax.set_title(kind, loc="left")
    ax.set_yticks([-1, 0, 1])
    print(kind, path[-1], 0.5 * path[-1][0] ** 2 + 50 * path[-1][1] ** 2)
axes[-1].set_xlabel("x (полого)")
for ax in axes:
    ax.set_ylabel("y (круто)")
fig.tight_layout()
fig.savefig(OUT / "02-adam.ravine.png", dpi=100, facecolor="white")
