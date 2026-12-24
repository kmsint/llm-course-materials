"""Figure for course lesson 12.3, step «Странная находка: якоря внимания».

Usage: python figures/sec12-attention-heatmap.py OUT_DIR
A schematic (not measured) attention map with a causal mask: bright diagonal (neighbours)
and bright first four columns (attention sinks). Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 34})

n, sinks = 24, 4
rng = np.random.default_rng(0)
m = np.full((n, n), np.nan)
for i in range(n):
    for j in range(i + 1):
        v = 0.08 + 0.08 * rng.random() + 0.75 * np.exp(-(i - j) / 2.0)
        if j < sinks:
            v = max(v, 0.62 + 0.25 * rng.random() - 0.06 * j)
        m[i, j] = min(v, 1.0)

fig, ax = plt.subplots(figsize=(10, 10.6), dpi=100)
ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
ax.add_patch(plt.Rectangle((-0.5, -0.5), sinks, n, fill=False, ec="#D64541", lw=5))
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("на кого смотрят →")
ax.set_ylabel("кто смотрит (сверху вниз)")
ax.text(sinks + 0.2, 0.6, "← стоки:\n   первые токены", color="#D64541", va="top")
ax.text(n - 0.7, 7.2, "яркость —\nвес внимания", ha="right", color="#555")
ax.set_title("Схема (не измерения)", pad=16)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "03-attention-sinks.heatmap.png", facecolor="white")
plt.close(fig)
