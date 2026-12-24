"""Figure for course step 8.6 «Kaplan»: a power law on linear and on logarithmic axes (schematic numbers).

Usage: python figures/sec08-loglog.py OUT_DIR
Writes 03-kaplan.loglog.png.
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

n = np.logspace(6, 10, 200)
loss = 4 * (n / 1e6) ** -0.15  # made-up constants: only the shape matters
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9.5), dpi=100)
a.plot(n / 1e9, loss, lw=5, color="#4C78A8")
a.set_title("обычные оси: кривая", loc="left")
a.set_xlabel("параметров, млрд")
b.loglog(n, loss, lw=5, color="#4C78A8")
b.set_title("логарифмические оси: прямая", loc="left")
b.set_xlabel("параметров")
b.set_xticks([1e6, 1e7, 1e8, 1e9, 1e10], ["1 млн", "10 млн", "100 млн", "1 млрд", "10 млрд"], fontsize=21)
b.set_yticks([1, 2, 4], ["1", "2", "4"])
b.set_ylim(0.9, 4.8)
b.minorticks_off()
for ax in (a, b):
    ax.set_ylabel("лосс")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "03-kaplan.loglog.png", dpi=100, facecolor="white")
