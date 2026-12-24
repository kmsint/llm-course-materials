"""Figure for course step 8.3.2 «Разогрев, косинус и WSD»: three learning-rate schedules.

Usage: python figures/sec08-schedules.py OUT_DIR
Writes 02-schedules.curves.png. Same warmup (5%) and WSD decay (20%) as section 5 of notebooks/07a.
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 24})
WARMUP, TOTAL = 0.05, 300


def constant(s):
    return 1.0


def cosine(s):
    if s < WARMUP * TOTAL:
        return s / (WARMUP * TOTAL)
    progress = (s - WARMUP * TOTAL) / (TOTAL * (1 - WARMUP))
    return 0.5 * (1 + math.cos(math.pi * progress))


def wsd(s, decay=0.2):
    if s < WARMUP * TOTAL:
        return s / (WARMUP * TOTAL)
    if s < (1 - decay) * TOTAL:
        return 1.0
    return (TOTAL - s) / (decay * TOTAL)


panels = [("постоянный шаг", constant, "#7A7A7A"), ("разогрев + косинус", cosine, "#4C78A8"), ("WSD: разогрев, полка, спуск", wsd, "#F58518")]
fig, axes = plt.subplots(3, 1, figsize=(10, 10), dpi=100, sharex=True)
for ax, (title, fn, color) in zip(axes, panels):
    ax.plot(range(TOTAL + 1), [fn(s) for s in range(TOTAL + 1)], lw=5, color=color)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 1], ["0", "max"])
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("шаг обучения (всего 300)")
fig.tight_layout()
fig.savefig(OUT / "02-schedules.curves.png", dpi=100, facecolor="white")
