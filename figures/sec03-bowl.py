"""Figure for course step 3.2.1 «Ликбез: производная — это наклон», the paragraph on why the toy
loss is a parabola.

Usage: python figures/sec03-bowl.py OUT_DIR
Writes 01-derivative.bowl.png: left, an invented bumpy "real" loss curve with the parabola that fits
its lowest trough (dashed; it parts from the curve away from the trough); right, the same trough
zoomed in, where the curve and the parabola are almost indistinguishable. The parabola is the
second-order fit at the minimum: f(m) + f''(m) (w - m)^2 / 2, f'' taken numerically.
Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "mathtext.fontset": "dejavusans"})

BLUE = "#1F77B4"
GREY = "#7A7A7A"
RED = "#D62728"


def f(w):
    return 2.2 + 0.05 * (w - 5) ** 2 + 0.55 * np.sin(1.7 * w) + 0.25 * np.cos(3.1 * w + 1)


WS = np.linspace(0, 10, 4001)
m = WS[np.argmin(f(WS))]  # the lowest trough on the plotted range
d = 1e-3
curv = (f(m + d) - 2 * f(m) + f(m - d)) / d**2


def bowl(w):
    return f(m) + curv / 2 * (w - m) ** 2


ZOOM = 0.35  # half-width of the zoomed window

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.45, 1]})

left.plot(WS, f(WS), color="black", lw=2.2, label="функция потерь")
near = np.abs(WS - m) < 1.6
left.plot(WS[near], bowl(WS[near]), "--", color=BLUE, lw=1.8, label="парабола")
y_lo, y_hi = f(m) - 0.08, bowl(m + ZOOM) + 0.08
left.add_patch(Rectangle((m - ZOOM, y_lo), 2 * ZOOM, y_hi - y_lo, fill=False, ec=RED, lw=1.6))
left.text(m, y_lo - 0.1, "приблизим", ha="center", va="top", color=RED, fontsize=11)
left.set_title("Неровная «настоящая» функция потерь", fontsize=13)
left.set_xlim(0, 10)
left.set_ylim(f(WS).min() - 0.45, f(WS).max() + 0.3)
left.legend(loc="lower left", frameon=False, fontsize=11)

zw = np.linspace(m - ZOOM, m + ZOOM, 400)
right.plot(zw, f(zw), color="black", lw=2.6, label="функция потерь")
right.plot(zw, bowl(zw), "--", color=BLUE, lw=2.0, label="парабола")
right.plot([m], [f(m)], "o", color=RED, ms=7, zorder=5)
right.text(m, f(m) - 0.012, "дно", ha="center", va="top", color=RED, fontsize=11)
right.set_title("Её дно крупным планом", fontsize=13)
right.set_xlim(m - ZOOM, m + ZOOM)
right.set_ylim(y_lo, y_hi)
right.legend(loc="upper center", frameon=False, fontsize=11)
for side in ("top", "right", "bottom", "left"):
    right.spines[side].set_color(RED)

for ax in (left, right):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("ручка $w$ →")
    ax.set_ylabel("потери")
for side in ("top", "right"):
    left.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig(OUT / "01-derivative.bowl.png", dpi=150)
print(f"trough at w={m:.3f}, f={f(m):.3f}, f''={curv:.3f}; max gap in zoom: {np.abs(f(zw) - bowl(zw)).max():.4f}")
