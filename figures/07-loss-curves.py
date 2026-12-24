"""Four schematic loss curves for the matching quiz of lesson 8.4 (synthetic, not real runs).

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
healthy_val = 1.75 + 2.3 * np.exp(-s / 120) + 0.25 * np.exp(-s / 900) + noise(0.015)
spike = healthy.copy()
bump = np.concatenate([np.linspace(0, 1.6, 8), np.linspace(1.6, 0, 32)])
spike[520:560] += bump
spike_val = healthy_val.copy()
spike_val[520:560] += 0.8 * bump
diverge = 1.6 + 2.4 * np.exp(-s / 120) + noise(0.02)
diverge[380:] = diverge[380] + np.exp((s[380:] - 380) / 40) - 1
diverge = np.where(diverge > 6, np.nan, diverge)
diverge_val = 1.75 + 2.3 * np.exp(-s / 120) + noise(0.015)
diverge_val[380:] = diverge_val[380] + np.exp((s[380:] - 380) / 40) - 1
diverge_val = np.where(diverge_val > 6, np.nan, diverge_val)
train = 1.2 + 2.8 * np.exp(-s / 150) - 0.0004 * s + noise(0.015)
val = 1.75 + 2.25 * np.exp(-s / 150) + 0.0009 * np.maximum(s - 300, 0) + noise(0.015)

# Every panel shows both curves, so the overfitting one cannot be spotted by its legend alone.
plt.rcParams.update({"font.size": 24})
fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
panels = [
    ("А", [(healthy, "обучение"), (healthy_val, "проверка")]),
    ("Б", [(train, "обучение"), (val, "проверка")]),
    ("В", [(diverge, "обучение"), (diverge_val, "проверка")]),
    ("Г", [(spike, "обучение"), (spike_val, "проверка")]),
]
for ax, (name, lines) in zip(axes.flat, panels):
    for y, label in lines:
        ax.plot(s, y, label=label, lw=2)
    ax.set_title(name, loc="left", fontweight="bold")
    ax.set_ylim(0.5, 6)
    ax.grid(alpha=0.3)
    if name == "А":
        ax.legend()
axes[-1].set_xlabel("шаг обучения")
for ax in axes:
    ax.set_ylabel("лосс")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=100)
