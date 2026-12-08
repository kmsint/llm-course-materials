"""Schematic of four ways to split training across GPUs (lesson 8.5): data parallel, ZeRO-3/FSDP, tensor, pipeline.

Four GPUs, a model of four layers. Each panel shows what every GPU stores (coloured parts of a layer)
and which part of the batch it processes.

Run: uv run --no-project --with matplotlib python figures/08-parallelism.py OUT.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

GPUS, LAYERS = 4, 4
LAYER_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
EMPTY = "#EEEEEE"
BATCH_COLORS = ["#2E86AB", "#E4572E", "#76B041", "#FFC914"]

PANELS = [
    ("Параллелизм по данным", "каждая карта хранит всю модель\nи считает свою часть батча", "full", "split"),
    ("ZeRO-3 / FSDP", "каждая хранит четверть каждого слоя,\nперед вычислением собирает слой целиком", "rows", "split"),
    ("Тензорный", "каждая хранит и считает\nсвой кусок каждой матрицы", "cols", "same"),
    ("Конвейерный", "каждая хранит и считает свои слои;\nбатч идёт по картам, как по конвейеру", "layer", "same"),
]


def draw_panel(ax, title, caption, storage, batch):
    ax.set_xlim(-1.6, LAYERS * 1.2 + 0.2)
    ax.set_ylim(-0.9, GPUS * 1.1 + 0.4)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.text(LAYERS * 0.6 - 0.3, -0.75, caption, ha="center", va="center", fontsize=9.5)
    for g in range(GPUS):
        y = (GPUS - 1 - g) * 1.1
        ax.text(-1.55, y + 0.4, f"GPU {g + 1}", va="center", fontsize=9)
        # batch marker: which slice of the batch this GPU processes
        if batch == "split":
            ax.add_patch(Rectangle((-0.75, y + 0.1), 0.45, 0.6, color=BATCH_COLORS[g]))
        else:
            for k in range(GPUS):
                ax.add_patch(Rectangle((-0.75 + k * 0.1125, y + 0.1), 0.1125, 0.6, color=BATCH_COLORS[k]))
        for l in range(LAYERS):
            x = l * 1.2
            ax.add_patch(Rectangle((x, y), 1.0, 0.8, fill=False, ec="#555555", lw=0.8))
            if storage == "full" or (storage == "layer" and l == g):
                ax.add_patch(Rectangle((x, y), 1.0, 0.8, color=LAYER_COLORS[l]))
            elif storage == "rows":
                ax.add_patch(Rectangle((x, y), 1.0, 0.8, color=EMPTY))
                ax.add_patch(Rectangle((x, y + 0.8 - (g + 1) * 0.2), 1.0, 0.2, color=LAYER_COLORS[l]))
            elif storage == "cols":
                ax.add_patch(Rectangle((x, y), 1.0, 0.8, color=EMPTY))
                ax.add_patch(Rectangle((x + g * 0.25, y), 0.25, 0.8, color=LAYER_COLORS[l]))
            else:
                ax.add_patch(Rectangle((x, y), 1.0, 0.8, color=EMPTY))
            if g == 0:
                ax.text(x + 0.5, GPUS * 1.1 + 0.15, f"слой {l + 1}", ha="center", fontsize=8.5)
    ax.text(-0.52, GPUS * 1.1 + 0.15, "батч", ha="center", fontsize=8.5)


fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
for ax, panel in zip(axes.flat, PANELS):
    draw_panel(ax, *panel)
fig.tight_layout(h_pad=2.5)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "parallelism.png", dpi=110)
