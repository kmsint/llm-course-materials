"""Figures for course section 17 «LLM как агент»: the agent loop, context growth, subagent, MCP parts.

Usage: python figures/sec17-agents.py OUT_DIR
Every picture is 1000 px wide and stacked vertically; the smallest font is 24 pt at 100 dpi (33 px),
which stays above 11 px when Stepik shrinks the picture to a 343 px phone column.
The context sizes are the ones of step 17.2.5 (and of demos/context-cost). Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 24})

GREEN, BLUE, ORANGE, GREY = "#2E9E5B", "#2F6FDE", "#E08A1E", "#6B6F78"
FILL = {BLUE: "#e6eefc", GREEN: "#e2f3e9", ORANGE: "#fcf0dd", GREY: "#eef0f3"}


def canvas(height):
    """A 1000 x height px canvas with pixel coordinates, y growing downwards."""
    fig = plt.figure(figsize=(10, height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1000); ax.set_ylim(height, 0); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=18",
                                facecolor=FILL[color], edgecolor=color, lw=3))
    if not sub:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=27, fontweight="bold")
        return
    ax.text(x + w / 2, y + 40, title, ha="center", va="center", fontsize=27, fontweight="bold")
    ax.text(x + w / 2, y + 40 + (h - 40) / 2, sub, ha="center", va="center", fontsize=24, linespacing=1.3)


def arrow(ax, start, end, color=GREY, style="-|>"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": style, "color": color, "lw": 3, "mutation_scale": 30})


def save(fig, name):
    fig.savefig(OUT / name, dpi=100, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def loop():
    fig, ax = canvas(1080)
    x, w = 150, 760
    box(ax, x, 30, w, 150, "Контекст", "задача, инструменты, история", GREY)
    box(ax, x, 250, w, 150, "Модель", "читает весь контекст", BLUE)
    box(ax, x, 470, w, 150, "Вызов инструмента", "это просто текст", ORANGE)
    box(ax, x, 690, w, 150, "Харнесс", "проверяет и выполняет", GREEN)
    for top in (180, 400, 620):
        arrow(ax, (530, top + 5), (530, top + 65))
    # back edge: the result goes into the context
    ax.plot([x, 60, 60], [765, 765, 105], color=GREEN, lw=3)
    arrow(ax, (60, 105), (x - 4, 105), GREEN)
    ax.text(100, 435, "результат дописывается в контекст", rotation=90, ha="center", va="center",
            fontsize=24, color=GREEN)
    box(ax, x, 930, w, 120, "Нет вызова — это ответ", None, BLUE)
    ax.plot([x + w, 960, 960], [325, 325, 990], color=BLUE, lw=3, ls="--")
    arrow(ax, (960, 990), (x + w + 4, 990), BLUE)
    save(fig, "01-from-call-to-loop.loop.png")


def context():
    sizes = [8060, 9620, 10860, 13900, 14220, 15780, 16630, 16900, 17260]
    fig, ax = canvas(860)
    ax.text(500, 40, "Что модель читает на каждом шаге", ha="center", va="center", fontsize=27, fontweight="bold")
    left, scale = 100, 690 / max(sizes)
    for i, n in enumerate(sizes):
        y = 100 + i * 72
        old = sizes[i - 1] if i else 0
        ax.text(70, y + 26, str(i + 1), ha="center", va="center")
        ax.barh(y + 26, old * scale, left=left, height=52, color="#9db7e8")
        ax.barh(y + 26, (n - old) * scale, left=left + old * scale, height=52, color=ORANGE)
        ax.text(left + n * scale + 14, y + 26, f"{n:,}".replace(",", " "), va="center")
    ax.barh(780, 40, left=100, height=34, color="#9db7e8")
    ax.text(155, 780, "уже читала", va="center")
    ax.barh(780, 40, left=500, height=34, color=ORANGE)
    ax.text(555, 780, "новое", va="center")
    ax.text(100, 830, "По вертикали — номер шага, длина — в токенах", va="center", color=GREY)
    save(fig, "05-trace.context.png")


def subagent():
    fig, ax = canvas(880)
    box(ax, 40, 30, 920, 150, "Основной агент", "длинная история задачи", BLUE)
    box(ax, 40, 360, 920, 210, "Субагент: чистый контекст", "читает 20 файлов,\nего контекст распухает", ORANGE)
    box(ax, 40, 750, 920, 110, "Основной агент получает ответ", None, BLUE)
    arrow(ax, (90, 185), (90, 355))
    ax.text(130, 270, "задача: «найди, где\nобрабатываются платежи»", va="center", linespacing=1.3)
    arrow(ax, (90, 575), (90, 745))
    ax.text(130, 660, "только ответ: «billing/charge.py,\nстроки 40–85»", va="center", linespacing=1.3)
    save(fig, "02-subagent.scheme.png")


def mcp():
    fig, ax = canvas(830)
    ax.add_patch(FancyBboxPatch((30, 30), 940, 470, boxstyle="round,pad=0,rounding_size=22",
                                facecolor="white", edgecolor=BLUE, lw=3))
    ax.text(500, 80, "Хост: приложение с моделью", ha="center", va="center", fontsize=27, fontweight="bold")
    box(ax, 200, 140, 600, 110, "Модель и харнесс", None, BLUE)
    for x, name in ((70, "Клиент 1"), (530, "Клиент 2")):
        box(ax, x, 340, 400, 110, name, None, GREY)
        arrow(ax, (x + 200, 255), (x + 200, 335), style="<|-|>")
    for x, name, sub in ((70, "Сервер 1", "файлы"), (530, "Сервер 2", "трекер задач")):
        box(ax, x, 660, 400, 140, name, sub, GREEN)
        arrow(ax, (x + 200, 455), (x + 200, 655), style="<|-|>")
    ax.text(500, 580, "JSON-RPC", ha="center", va="center", color=GREY)
    save(fig, "02-how-it-works.hosts.png")


loop(); context(); subagent(); mcp()
