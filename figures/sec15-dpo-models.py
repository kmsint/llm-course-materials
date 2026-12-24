"""Figure for course step 15.4 «Идея DPO»: networks held during training, RLHF with PPO against DPO.

Usage: python figures/sec15-dpo-models.py OUT_DIR
Writes 02-dpo-idea.models.png. 1000 px wide, fonts >= 32 px, so labels stay readable at 343 px.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans"})

INK = "#1F2330"
TRAIN, FROZEN, EXTRA = ("#DCE8FB", "#2F6FDE"), ("#ECEDF1", "#8A8D96"), ("#FBEBD5", "#C9822B")
W, H = 1000, 860
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def title(y, s):
    ax.text(40, y, s, fontsize=30, color=INK, fontweight="bold", va="center")


def box(y, name, role, colors):
    face, edge = colors
    ax.add_patch(FancyBboxPatch((40, y), 920, 112, boxstyle="round,pad=0,rounding_size=16", fc=face, ec=edge, lw=3))
    ax.text(70, y + 36, name, fontsize=28, color=INK, va="center", fontweight="bold")
    ax.text(70, y + 82, role, fontsize=24, color=INK, va="center")


title(36, "RLHF с PPO: четыре сети")
box(70, "Обучаемая модель", "меняется", TRAIN)
box(194, "Модель после SFT", "заморожена: для KL-штрафа", FROZEN)
box(318, "Модель награды", "ставит оценки ответам", EXTRA)
box(442, "Value-модель", "«как идут дела» по ходу ответа", EXTRA)

title(612, "DPO: две сети")
box(646, "Обучаемая модель", "меняется", TRAIN)
ax.add_patch(FancyBboxPatch((40, 770), 920, 80, boxstyle="round,pad=0,rounding_size=16", fc=FROZEN[0], ec=FROZEN[1], lw=3))
ax.text(70, 810, "Модель после SFT — заморожена", fontsize=28, color=INK, va="center", fontweight="bold")
fig.savefig(OUT / "02-dpo-idea.models.png", dpi=100, facecolor="white")
print("wrote", OUT / "02-dpo-idea.models.png")
