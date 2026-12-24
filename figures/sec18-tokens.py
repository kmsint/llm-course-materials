"""Figures for section 18: how a picture becomes tokens (18.1, 18.3) and the CLIP similarity table (18.2).

Usage: python figures/sec18-tokens.py OUT_DIR
Writes 01-patches.grid.png, 01-shared-space.matrix.png, 01-llava.pipeline.png (1000 px wide; fonts are
at least 32 px there, so they stay readable on a 343 px phone column). Student-facing labels are Russian.
No token counts for concrete image sizes: two number quizzes of the section ask for them.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans"})

BLUE, ORANGE, GREEN, GREY, INK = "#2F6FDE", "#E8710A", "#2E9E5B", "#8A8D96", "#1d2430"
BIG, MID = 25, 23.5  # points at 100 dpi: about 35 px and 33 px


def canvas(height):
    """A 1000 x height px canvas with pixel coordinates, y growing downwards."""
    fig = plt.figure(figsize=(10, height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1000)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=100, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def text(ax, x, y, s, size=MID, **kw):
    ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va="center", color=kw.pop("color", INK), **kw)


def box(ax, x, y, w, h, label, color, size=MID, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", fc=fill, ec=color, lw=2.5))
    text(ax, x + w / 2, y + h / 2, label, size)


def arrow(ax, x, y1, y2):
    ax.annotate("", xy=(x, y2), xytext=(x, y1), arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 3, "mutation_scale": 28})


def cat(ax, x0, y0, side, clip=None):
    """A simple cat on a sky/grass background inside the square (x0, y0, side)."""
    parts = [
        Rectangle((x0, y0), side, side * 0.68, color="#cfe3fb"),
        Rectangle((x0, y0 + side * 0.68), side, side * 0.32, color="#cdebd3"),
        Circle((x0 + side * 0.5, y0 + side * 0.53), side * 0.27, color=ORANGE),
        Polygon([(x0 + side * 0.25, y0 + side * 0.43), (x0 + side * 0.27, y0 + side * 0.13), (x0 + side * 0.45, y0 + side * 0.29)], color=ORANGE),
        Polygon([(x0 + side * 0.75, y0 + side * 0.43), (x0 + side * 0.73, y0 + side * 0.13), (x0 + side * 0.55, y0 + side * 0.29)], color=ORANGE),
        Circle((x0 + side * 0.40, y0 + side * 0.50), side * 0.035, color=INK),
        Circle((x0 + side * 0.60, y0 + side * 0.50), side * 0.035, color=INK),
        Polygon([(x0 + side * 0.46, y0 + side * 0.60), (x0 + side * 0.54, y0 + side * 0.60), (x0 + side * 0.50, y0 + side * 0.65)], color=INK),
    ]
    for p in parts:
        ax.add_patch(p)
        if clip is not None:
            p.set_clip_path(clip)


def patches():
    fig, ax = canvas(1290)
    side, x0, y0 = 400, 300, 70
    text(ax, 500, 32, "1. Режем картинку на патчи", BIG)
    cat(ax, x0, y0, side)
    for i in range(5):
        ax.plot([x0 + i * side / 4] * 2, [y0, y0 + side], color="white", lw=5)
        ax.plot([x0, x0 + side], [y0 + i * side / 4] * 2, color="white", lw=5)
    arrow(ax, 500, 490, 545)
    text(ax, 500, 585, "2. Выкладываем патчи в ряд", BIG)
    cell, step = 150, side / 4
    # Patches 5, 6, 9, 10 of the 4 x 4 grid (the face), shown as the start of the row.
    for k, (col, row) in enumerate([(1, 1), (2, 1), (1, 2), (2, 2)]):
        x, y = 90 + k * 180, 630
        clip = Rectangle((x, y), cell, cell, transform=ax.transData)
        big = cell * side / step
        cat(ax, x - col * cell, y - row * cell, big, clip)
        ax.add_patch(Rectangle((x, y), cell, cell, fill=False, ec=GREY, lw=2))
    text(ax, 870, 705, "…", 36)
    arrow(ax, 500, 800, 855)
    text(ax, 500, 895, "3. Каждый патч → вектор + позиция", BIG)
    for k in range(4):
        x = 90 + k * 180
        for j, shade in enumerate(["#2F6FDE", "#8fb1ee", "#5a8ce6", "#c3d5f6"]):
            ax.add_patch(Rectangle((x + 50, 940 + j * 32), 50, 30, color=shade))
    text(ax, 870, 1002, "…", 36)
    arrow(ax, 500, 1085, 1140)
    box(ax, 90, 1160, 820, 100, "4. Обычный трансформер-энкодер", BLUE, BIG, "#eaf1fd")
    save(fig, "01-patches.grid.png")


def matrix():
    fig, ax = canvas(880)
    names = ["кошка", "пёс", "дом", "лодка"]
    text(ax, 610, 40, "векторы подписей", BIG, color=BLUE)
    left, top, cell = 250, 140, 180
    for i, name in enumerate(names):
        text(ax, left + i * cell + cell / 2, 105, f"«{name}»")
        text(ax, left - 20, top + i * cell + cell / 2, f"фото\n{'кошки' if i == 0 else 'пса' if i == 1 else 'дома' if i == 2 else 'лодки'}", ha="right")
        for j in range(4):
            good = i == j
            ax.add_patch(Rectangle((left + j * cell + 4, top + i * cell + 4), cell - 8, cell - 8, color="#2E9E5B" if good else "#eef0f4"))
            text(ax, left + j * cell + cell / 2, top + i * cell + cell / 2, "ближе" if good else "дальше", color="white" if good else "#5d6878")
    save(fig, "01-shared-space.matrix.png")


def llava():
    fig, ax = canvas(1200)
    box(ax, 250, 20, 500, 90, "картинка", ORANGE, BIG)
    arrow(ax, 500, 120, 165)
    box(ax, 150, 180, 700, 130, "кодировщик картинок\n(ViT из CLIP)", ORANGE)
    arrow(ax, 500, 320, 365)
    box(ax, 150, 380, 700, 90, "векторы патчей", ORANGE)
    arrow(ax, 500, 480, 525)
    box(ax, 150, 540, 700, 90, "переходник", GREEN, BIG, "#e6f5ec")
    arrow(ax, 500, 640, 685)
    text(ax, 500, 725, "один общий контекст:", BIG)
    for k in range(3):
        box(ax, 45 + k * 115, 770, 100, 90, "…" if k == 1 else "■", ORANGE, BIG, "#fdf0e2")
    for k, word in enumerate(["Что", "не так", "?"]):
        box(ax, 420 + [0, 170, 390][k], 770, [155, 205, 90][k], 90, word, BLUE, MID, "#eaf1fd")
    text(ax, 210, 895, "из картинки", color=ORANGE)
    text(ax, 660, 895, "из текста вопроса", color=BLUE)
    arrow(ax, 500, 925, 970)
    box(ax, 150, 985, 700, 90, "языковая модель", BLUE, BIG, "#eaf1fd")
    arrow(ax, 500, 1085, 1120)
    text(ax, 500, 1155, "ответ: токен за токеном", BIG)
    save(fig, "01-llava.pipeline.png")


patches()
matrix()
llava()
