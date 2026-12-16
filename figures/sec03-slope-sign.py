"""Figure for course step 3.2.1 «Ликбез: производная — это наклон», the paragraph on the sign of the slope.

Usage: python figures/sec03-slope-sign.py OUT_DIR
Writes 01-derivative.slope-sign.png: three panels on the same arbitrary curve (deliberately not the
step's parabola) — positive, negative and zero slope. Each shows the knob moving right (w → w + h),
what the loss does, the tangent, and which way to turn the knob. Student-facing labels are Russian.
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "mathtext.fontset": "dejavusans"})

RED = "#D62728"
GREEN = "#2CA02C"
BLUE = "#1F77B4"
GREY = "#7A7A7A"
H = 0.7  # the nudge is exaggerated so it is visible; in the text h is tiny


def f(w):
    return 3 + 1.2 * np.sin(w) + 0.1 * w


def slope(w):
    return 1.2 * math.cos(w) + 0.1


# The trough of the curve: 1.2 cos w + 0.1 = 0 on the falling-then-rising stretch.
W_MIN = 2 * math.pi - math.acos(-0.1 / 1.2)

PANELS = [
    (5.6, "Наклон больше нуля", "вправо — в гору"),
    (2.5, "Наклон меньше нуля", "вправо — под гору"),
    (W_MIN, "Наклон равен нулю", "дно: ровное место"),
]


def panel(ax, w0, title, subtitle):
    ws = np.linspace(-0.3, 7.2, 400)
    ax.plot(ws, f(ws), color="black", lw=2.2)
    s = slope(w0)
    y0 = f(w0)
    ax.plot([w0 - 0.9, w0 + 0.9], [y0 - 0.9 * s, y0 + 0.9 * s], "--", color=BLUE, lw=1.6)

    if abs(s) > 1e-6:
        y1 = f(w0 + H)
        up = y1 > y0
        ax.annotate("", xy=(w0 + H, y0), xytext=(w0, y0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.8))
        ax.text(w0 + H / 2, y0 + (-0.12 if up else 0.1), "сдвиг\nвправо", ha="center",
                va="top" if up else "bottom", fontsize=10, color=GREY)
        ax.annotate("", xy=(w0 + H, y1), xytext=(w0 + H, y0),
                    arrowprops=dict(arrowstyle="->", color=RED if up else GREEN, lw=2.2))
        ax.text(w0 + H + 0.12, (y0 + y1) / 2, "потери\nвыросли" if up else "потери\nупали",
                ha="left", va="center", fontsize=10, color=RED if up else GREEN)
        go_left = s > 0
        ax.annotate("", xy=(w0 + (-1.1 if go_left else 1.1), 1.05), xytext=(w0, 1.05),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.6, mutation_scale=16))
        ax.text(w0 + (-0.55 if go_left else 0.55), 0.8, "крутим влево" if go_left else "крутим вправо",
                ha="center", va="top", fontsize=11, color=GREEN)
    else:
        ax.text(w0, 0.8, "крутить некуда", ha="center", va="top", fontsize=11, color=GREEN)
    ax.plot([w0], [y0], "o", color=RED, ms=8, zorder=5)

    ax.set_title(f"{title}\n{subtitle}", fontsize=13)
    ax.set_xlim(-0.3, 7.2)
    ax.set_ylim(0.3, 5.1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("ручка $w$ →")
    ax.set_ylabel("потери")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, (w0, title, subtitle) in zip(axes, PANELS):
    panel(ax, w0, title, subtitle)
fig.tight_layout()
fig.savefig(OUT / "01-derivative.slope-sign.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", OUT / "01-derivative.slope-sign.png", "slopes:", [round(slope(w), 3) for w, _, _ in PANELS])
