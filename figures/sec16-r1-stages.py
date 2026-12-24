"""Figure for course step 16.4 «DeepSeek-R1: доводим до продукта»: the four training stages (R1 paper, 2.3).

Usage: python figures/sec16-r1-stages.py OUT_DIR
Writes 03-r1.stages.png. 1000 px wide, fonts >= 32 px, so labels stay readable at 343 px.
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

INK, GREY = "#1F2330", "#8A8D96"
BASE, SFT, RL = ("#ECEDF1", "#8A8D96"), ("#DCE8FB", "#2F6FDE"), ("#FBEBD5", "#C9822B")
W, H = 1000, 1000
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def box(y, h, lines, colors):
    face, edge = colors
    ax.add_patch(FancyBboxPatch((40, y), 920, h, boxstyle="round,pad=0,rounding_size=16", fc=face, ec=edge, lw=3))
    for i, (s, bold) in enumerate(lines):
        ax.text(500, y + h / 2 + (i - (len(lines) - 1) / 2) * 46, s, fontsize=28 if bold else 25, color=INK,
                ha="center", va="center", fontweight="bold" if bold else "normal")


def arrow(y):
    ax.annotate("", xy=(500, y + 44), xytext=(500, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=4, mutation_scale=30))


box(20, 70, [("base-модель", True)], BASE); arrow(96)
box(146, 116, [("1. SFT: холодный старт", True), ("несколько тысяч рассуждений", False)], SFT); arrow(268)
box(318, 116, [("2. RL на рассуждения", True), ("проверяемая награда", False)], RL); arrow(440)
box(490, 162, [("3. Новые данные", True), ("≈800 тысяч отобранных примеров", False), ("SFT заново с base-модели", False)], SFT); arrow(658)
box(708, 162, [("4. Финальный RL", True), ("рассуждения, полезность,", False), ("безопасность", False)], RL); arrow(876)
box(926, 70, [("DeepSeek-R1", True)], BASE)
fig.savefig(OUT / "03-r1.stages.png", dpi=100, facecolor="white")
print("wrote", OUT / "03-r1.stages.png")
