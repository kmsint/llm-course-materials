"""Four schematic loss curves for the matching quiz of lesson 7.4 (synthetic, not real runs).

Run: uv run --no-project --with matplotlib --with numpy python figures/07-loss-curves.py OUT.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
s = np.arange(1000)
noise = lambda k: rng.normal(0, k, s.size)

healthy = 1.6 + 2.4 * np.exp(-s / 120) + 0.25 * np.exp(-s / 900) + noise(0.02)
spike = healthy.copy()
spike[520:560] += np.concatenate([np.linspace(0, 1.6, 8), np.linspace(1.6, 0, 32)])
diverge = 1.6 + 2.4 * np.exp(-s / 120) + noise(0.02)
diverge[380:] = diverge[380] + np.exp((s[380:] - 380) / 40) - 1
diverge = np.where(diverge > 6, np.nan, diverge)
train = 1.2 + 2.8 * np.exp(-s / 150) - 0.0004 * s + noise(0.015)
val = 1.75 + 2.25 * np.exp(-s / 150) + 0.0009 * np.maximum(s - 300, 0) + noise(0.015)

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
panels = [
    ("А", [(healthy, "обучение")]),
    ("Б", [(spike, "обучение")]),
    ("В", [(diverge, "обучение")]),
    ("Г", [(train, "обучение"), (val, "проверка")]),
]
for ax, (name, lines) in zip(axes.flat, panels):
    for y, label in lines:
        ax.plot(s, y, label=label, lw=1.2)
    ax.set_title(name, fontsize=16, loc="left")
    ax.set_ylim(0.5, 6)
    ax.grid(alpha=0.3)
    if len(lines) > 1:
        ax.legend()
for ax in axes[1]:
    ax.set_xlabel("шаг обучения")
for ax in axes[:, 0]:
    ax.set_ylabel("лосс")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
