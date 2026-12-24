"""Figure for course lesson 12.5, step «Начало и конец помнятся лучше».

Usage: python figures/sec12-u-shape.py OUT_DIR
A schematic (not measured) U-shaped curve: accuracy against the position of the needed
document in the context. No numbers on purpose. Student-facing labels are Russian.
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

x = np.linspace(0, 1, 200)
y = 0.45 + 0.42 * (1 - x) ** 3 + 0.36 * x ** 3

fig, ax = plt.subplots(figsize=(10, 7.6), dpi=100)
ax.plot(x, y, color="#2F6FDE", lw=6)
ax.set_xlim(-0.03, 1.03); ax.set_ylim(0.3, 1.0)
ax.set_xticks([0, 0.5, 1], ["начало", "середина", "конец"])
ax.set_yticks([])
ax.set_ylabel("точность ответа")
ax.set_xlabel("где лежит нужный документ")
ax.set_title("Схема (не измерения)", pad=16)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "02-lost-in-the-middle.u-shape.png", facecolor="white")
plt.close(fig)
