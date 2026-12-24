"""Schematic of four ways to split training across GPUs (lesson 9.5): data parallel, ZeRO-3/FSDP, tensor, pipeline.

Four GPUs, a model of four layers. Each panel shows what every GPU stores (coloured parts of a layer)
and which part of the batch it processes.

The panels are stacked in one column, with fonts of 32 px and more in a 1000 px image: the figure stays
readable when a phone shrinks it to 343 px.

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
    ("Параллелизм по данным", "у каждой карты вся модель\nи своя часть батча", "full", "split"),
    ("ZeRO-3 / FSDP", "у каждой по четверти слоя,\nперед вычислением слой собирают", "rows", "split"),
    ("Тензорный", "у каждой свой кусок\nкаждой матрицы", "cols", "same"),
    ("Конвейерный", "у каждой свой слой,\nбатч идёт с карты на карту", "layer", "same"),
]
FONT = 24  # pt at dpi 100 = 33 px


def draw_panel(ax, title, caption, storage, batch):
    ax.set_xlim(0, 1000)
    ax.set_ylim(520, 0)  # pixel-like coordinates, y grows downwards
    ax.axis("off")
    ax.text(500, 30, title, ha="center", va="center", fontsize=FONT + 2, fontweight="bold")
    ax.text(160, 100, "батч", ha="center", va="center", fontsize=FONT)
    for l in range(LAYERS):
        ax.text(305 + l * 180, 100, f"слой {l + 1}", ha="center", va="center", fontsize=FONT)
    for g in range(GPUS):
        y = 130 + g * 65
        ax.text(10, y + 25, f"GPU {g + 1}", va="center", fontsize=FONT)
        # batch marker: which slice of the batch this GPU processes
        if batch == "split":
            ax.add_patch(Rectangle((135, y), 50, 50, color=BATCH_COLORS[g]))
        else:
            for k in range(GPUS):
                ax.add_patch(Rectangle((135 + k * 12.5, y), 12.5, 50, color=BATCH_COLORS[k]))
        for l in range(LAYERS):
            x = 230 + l * 180
            ax.add_patch(Rectangle((x, y), 150, 50, color=EMPTY, lw=0))
            if storage == "full" or (storage == "layer" and l == g):
                ax.add_patch(Rectangle((x, y), 150, 50, color=LAYER_COLORS[l], lw=0))
            elif storage == "rows":
                ax.add_patch(Rectangle((x, y + g * 12.5), 150, 12.5, color=LAYER_COLORS[l], lw=0))
            elif storage == "cols":
                ax.add_patch(Rectangle((x + g * 37.5, y), 37.5, 50, color=LAYER_COLORS[l], lw=0))
            ax.add_patch(Rectangle((x, y), 150, 50, fill=False, ec="#555555", lw=1.2))
    ax.text(500, 447, caption, ha="center", va="center", fontsize=FONT, linespacing=1.25)


fig, axes = plt.subplots(4, 1, figsize=(10, 20.8), dpi=100)
for ax, panel in zip(axes, PANELS):
    draw_panel(ax, *panel)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0)
for y in (0.25, 0.5, 0.75):
    fig.add_artist(plt.Line2D([0.02, 0.98], [y, y], color="#cccccc", lw=2))
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "parallelism.png", dpi=100)
