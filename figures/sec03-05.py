"""Figures for sections 4-6 of the course (RNN, LSTM, attention, transformer).

Usage: python figures/sec03-05.py OUT_DIR
Writes PNG files named after the course steps that embed them. Student-facing labels are Russian.
The attention heatmap uses the same hand-set matrices as notebooks/04-attention.ipynb (section 5),
so the numbers in the figure match what the notebook prints.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})

INK = "#222222"
BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
RED = "#E45756"
GREY = "#9E9E9E"
LIGHT = {"blue": "#DCE6F2", "orange": "#FDE6D2", "green": "#DDEFD9", "red": "#F9DCDC", "grey": "#EEEEEE"}


def box(ax, x, y, w, h, text, fc, ec=INK, fs=12, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.6, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


# --- 3.2 RNN unrolled over «дядя» -------------------------------------------------------------
def rnn_unrolled():
    fig, ax = canvas(10, 4.9, (-0.6, 10.4), (-0.4, 4.9))
    inputs, targets = ["д", "я", "д", "я"], ["я", "д", "я", "␣"]
    xs = [1.8, 4.1, 6.4, 8.7]
    ax.text(-0.3, 1.6, "$h_0$\n(нули)", ha="center", va="center", fontsize=12)
    for i, x in enumerate(xs):
        box(ax, x, 1.6, 1.4, 0.9, "блок\n$W_x, W_h, b$", LIGHT["blue"], fs=11)
        ax.text(x, 0.1, f"«{inputs[i]}»", ha="center", va="center", fontsize=14)
        arrow(ax, x, 0.35, x, 1.13)
        arrow(ax, x, 2.07, x, 2.68, color=ORANGE)
        ax.text(x + 0.12, 2.36, f"$h_{i + 1}$", ha="left", va="center", fontsize=12, color=BLUE)
        box(ax, x, 3.1, 1.7, 0.8, "выходной слой\n$W_y, b_y$ + softmax", LIGHT["orange"], ec=ORANGE, fs=9.5)
        arrow(ax, x, 3.52, x, 4.2, color=ORANGE)
        ax.text(x, 4.5, f"«{targets[i]}»?", ha="center", va="center", fontsize=14, color=ORANGE)
        prev = xs[i - 1] + 0.72 if i else 0.15
        arrow(ax, prev, 1.6, x - 0.72, 1.6, color=BLUE, lw=2.2)
        ax.text((prev + x - 0.72) / 2, 1.82, f"$h_{i}$", ha="center", fontsize=12, color=BLUE)
    arrow(ax, xs[-1] + 0.72, 1.6, 10.2, 1.6, color=BLUE, lw=2.2)
    ax.text(10.0, 1.82, "$h_4$", ha="center", fontsize=12, color=BLUE)
    ax.text(5.25, -0.35, "одни и те же веса в каждой копии блока и в каждой копии выходного слоя", ha="center", fontsize=11, color=GREY)
    save(fig, "03-02-unrolling.rnn-unrolled.png")


# --- 3.4 LSTM conveyor ----------------------------------------------------------------------------
def lstm_conveyor():
    fig, ax = canvas(10, 4.2, (-0.5, 10.5), (-0.6, 4.2))
    # conveyor belt
    ax.add_patch(FancyBboxPatch((0.2, 3.05), 9.6, 0.5, boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc=LIGHT["green"], ec=GREEN, lw=1.4))
    ax.text(0.0, 3.3, "$c_{t-1}$", ha="right", va="center", fontsize=14)
    ax.text(10.0, 3.3, "$c_t$", ha="left", va="center", fontsize=14)
    ax.text(5.0, 3.95, "лента памяти: только «стереть часть» и «дописать»", ha="center", fontsize=11, color=GREEN)
    for x, sym, col in [(3.0, "×", RED), (6.0, "+", GREEN)]:
        ax.add_patch(plt.Circle((x, 3.3), 0.32, fc="white", ec=col, lw=2))
        ax.text(x, 3.3, sym, ha="center", va="center", fontsize=18, color=col, weight="bold")
    box(ax, 3.0, 1.6, 1.9, 0.8, "забывание $f_t$\n(0…1)", LIGHT["red"], fs=11)
    arrow(ax, 3.0, 2.0, 3.0, 2.97, color=RED)
    box(ax, 5.15, 1.6, 1.45, 0.8, "вход $i_t$\n(0…1)", LIGHT["orange"], fs=11)
    box(ax, 6.85, 1.6, 1.6, 0.8, "кандидат $g_t$", LIGHT["orange"], fs=11)
    ax.add_patch(plt.Circle((6.0, 2.45), 0.25, fc="white", ec=ORANGE, lw=1.8))
    ax.text(6.0, 2.45, "×", ha="center", va="center", fontsize=14, color=ORANGE)
    arrow(ax, 5.15, 2.0, 5.85, 2.3, color=ORANGE)
    arrow(ax, 6.85, 2.0, 6.15, 2.3, color=ORANGE)
    arrow(ax, 6.0, 2.7, 6.0, 2.97, color=ORANGE)
    box(ax, 8.8, 1.6, 1.6, 0.8, "выход $o_t$", LIGHT["blue"], fs=11)
    arrow(ax, 8.4, 3.05, 8.8, 2.0, color=BLUE, style="-", ls="--")
    arrow(ax, 8.8, 1.2, 8.8, 0.25, color=BLUE)
    ax.text(8.8, -0.05, "$h_t$ — «держу в голове»", ha="center", fontsize=11, color=BLUE)
    ax.text(0.9, 1.6, "все вентили\nчитают\n$x_t$ и $h_{t-1}$", ha="center", va="center", fontsize=11)
    for x in [3.0, 5.15, 6.85, 8.8]:
        arrow(ax, 1.7, 1.15, x, 1.18, color=GREY, lw=1.0, rad=0.12)
    ax.text(5.0, -0.5, "назад по ленте градиент умножается только на $f_t$: при $f_t≈1$ сигнал не затухает",
            ha="center", fontsize=11, color=INK)
    save(fig, "03-04-conveyor.lstm.png")


# --- 4.4 self-attention heatmap (same matrices as notebook 04) ---------------------------------
def attention_heatmap():
    words = ["онегин", "встретил", "татьяну", "и", "он", "улыбнулся"]
    X = np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 1, 0],
                  [0, 0, 1, 0, 0]], dtype=float)
    W_Q = np.zeros((5, 5))
    W_Q[3, 0] = 8.0
    W_Q[4, 1] = 8.0
    Q, K = X @ W_Q, X
    weights = softmax(Q @ K.T / np.sqrt(5))
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), words, rotation=30, ha="right")
    ax.set_yticks(range(6), words)
    ax.set_xlabel("на кого смотрит (ключ)")
    ax.set_ylabel("кто смотрит (запрос)")
    for i in range(6):
        for j in range(6):
            v = weights[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=10,
                    color="white" if v > 0.5 else INK)
    ax.set_title("Веса self-attention: строка «он» почти целиком смотрит на «онегин»", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "04-04-notebook.heatmap.png")
    return weights


# --- 4.4 matrix form with shapes -----------------------------------------------------------------
def matrix_shapes():
    fig, ax = canvas(12.5, 3.6, (-0.3, 12.6), (-0.7, 3.1))

    def mat(x, y, w, h, label, shape, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=INK, lw=1.3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=14)
        ax.text(x + w / 2, y - 0.3, shape, ha="center", va="center", fontsize=11, color=GREY)

    mat(0.0, 0.4, 0.9, 1.8, "$X$", "n × d", LIGHT["grey"])
    ax.text(1.3, 1.3, "→", fontsize=20, ha="center", va="center")
    ax.text(1.3, 2.45, "$\\cdot W_Q, W_K, W_V$", fontsize=10, ha="center")
    for k, (lab, fc) in enumerate([("$Q$", LIGHT["blue"]), ("$K$", LIGHT["orange"]), ("$V$", LIGHT["green"])]):
        mat(1.7 + k * 0.85, 0.4, 0.65, 1.8, lab, "n × d", fc)
    ax.text(4.55, 1.3, "→", fontsize=20, ha="center", va="center")
    mat(5.0, 0.4, 1.8, 1.8, "$QK^\\top/\\sqrt{d}$", "n × n", LIGHT["blue"])
    ax.text(7.15, 1.3, "→", fontsize=20, ha="center", va="center")
    ax.text(7.15, 2.35, "softmax\nпо строкам", fontsize=10, ha="center", va="bottom")
    mat(7.5, 0.4, 1.8, 1.8, "веса", "n × n, строка = 1", LIGHT["orange"])
    ax.text(9.6, 1.3, "·", fontsize=24, ha="center", va="center")
    mat(9.9, 0.4, 0.65, 1.8, "$V$", "n × d", LIGHT["green"])
    ax.text(10.9, 1.3, "=", fontsize=18, ha="center", va="center")
    mat(11.25, 0.4, 0.9, 1.8, "выход", "n × d", LIGHT["grey"])
    ax.text(6.0, 2.95, "n токенов на входе → n векторов на выходе; каждый выход — смесь строк V", ha="center",
            fontsize=11)
    save(fig, "04-04-matrix-form.shapes.png")


# --- 5.1 encoder-decoder overview ------------------------------------------------------------------
def transformer_overview():
    fig, ax = canvas(9, 6.8, (-0.5, 9.5), (-1.2, 6.4))
    # encoder
    ax.add_patch(FancyBboxPatch((0.4, 1.4), 3.2, 3.2, boxstyle="round,pad=0.05,rounding_size=0.15", fc="white",
                                ec=BLUE, lw=1.6, ls="--"))
    ax.text(0.5, 4.85, "энкодер × 6", ha="left", fontsize=12, color=BLUE, weight="bold")
    box(ax, 2.0, 2.3, 2.7, 0.75, "self-attention", LIGHT["blue"], fs=11)
    box(ax, 2.0, 3.6, 2.7, 0.75, "FFN", LIGHT["green"], fs=11)
    arrow(ax, 2.0, 2.68, 2.0, 3.22)
    ax.text(2.0, 0.35, "оригинал: «я тебя люблю»\n+ позиции", ha="center", va="center", fontsize=11)
    arrow(ax, 2.0, 0.75, 2.0, 1.92)
    # decoder
    ax.add_patch(FancyBboxPatch((5.4, 0.9), 3.2, 4.4, boxstyle="round,pad=0.05,rounding_size=0.15", fc="white",
                                ec=ORANGE, lw=1.6, ls="--"))
    ax.text(7.0, 5.55, "декодер × 6", ha="center", fontsize=12, color=ORANGE, weight="bold")
    box(ax, 7.0, 1.6, 2.7, 0.75, "self-attention\nс маской", LIGHT["orange"], fs=11)
    box(ax, 7.0, 2.95, 2.7, 0.75, "внимание на энкодер", LIGHT["red"], fs=11)
    box(ax, 7.0, 4.3, 2.7, 0.75, "FFN", LIGHT["green"], fs=11)
    arrow(ax, 7.0, 1.98, 7.0, 2.57)
    arrow(ax, 7.0, 3.33, 7.0, 3.92)
    ax.text(7.0, -0.2, "уже написано: «I love»\n+ позиции", ha="center", va="center", fontsize=11)
    arrow(ax, 7.0, 0.2, 7.0, 1.22)
    arrow(ax, 7.0, 4.68, 7.0, 5.9)
    ax.text(7.0, 6.15, "softmax → следующее слово: «you»", ha="center", fontsize=11)
    # cross attention arrow
    arrow(ax, 2.0, 3.98, 2.0, 5.3, color=RED, lw=2.2, style="-")
    arrow(ax, 2.0, 5.3, 5.62, 3.05, color=RED, lw=2.2, rad=-0.25)
    ax.text(2.0, 5.55, "выход энкодера", ha="center", fontsize=10, color=RED)
    ax.text(4.6, 4.45, "K, V", ha="center", fontsize=12, color=RED, weight="bold")
    ax.text(4.55, 2.45, "Q — от\nдекодера", ha="center", fontsize=10, color=RED)
    ax.text(4.5, -1.0, "вокруг каждой части — остаточная связь и LayerNorm («Add & Norm»)", ha="center",
            fontsize=10, color=GREY)
    save(fig, "05-01-the-paper.overview.png")


# --- 5.2 multi-head split / concat ------------------------------------------------------------------
def multihead():
    fig, ax = canvas(11, 4.4, (-0.3, 11.3), (-0.6, 4.2))
    ax.add_patch(plt.Rectangle((0.0, 1.5), 0.5, 2.4, fc=LIGHT["grey"], ec=INK))
    ax.text(0.25, 1.2, "512", ha="center", fontsize=11)
    ax.text(0.25, 4.05, "токен", ha="center", fontsize=11)
    cols = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#EECA3B", "#B279A2", "#FF9DA6"]
    for h in range(8):
        y = 3.75 - h * 0.42
        arrow(ax, 0.55, 2.7, 1.9, y, color=GREY, lw=0.8)
        ax.add_patch(plt.Rectangle((2.0, y - 0.15), 2.2, 0.3, fc=cols[h], ec=INK, lw=0.8, alpha=0.85))
        ax.text(3.1, y, f"голова {h + 1}: Q,K,V по 64", ha="center", va="center", fontsize=9, color="white"
                if h in (0, 6) else INK)
        arrow(ax, 4.25, y, 5.4, y, color=GREY, lw=0.8)
        ax.add_patch(plt.Rectangle((5.5, y - 0.15), 0.9, 0.3, fc=cols[h], ec=INK, lw=0.8, alpha=0.85))
    ax.text(5.95, 4.05, "выходы по 64", ha="center", fontsize=10)
    ax.text(6.9, 2.3, "→", fontsize=20, ha="center", va="center")
    for h in range(8):
        ax.add_patch(plt.Rectangle((7.3, 3.65 - h * 0.3), 0.5, 0.3, fc=cols[h], ec=INK, lw=0.6, alpha=0.85))
    ax.text(7.55, 1.2, "склейка\n8 × 64 = 512", ha="center", fontsize=10)
    ax.text(8.25, 2.3, "→", fontsize=20, ha="center", va="center")
    box(ax, 9.1, 2.3, 1.1, 0.9, "$W_O$", LIGHT["blue"], fs=14)
    ax.text(9.95, 2.3, "→", fontsize=20, ha="center", va="center")
    ax.add_patch(plt.Rectangle((10.3, 1.5), 0.5, 2.4, fc=LIGHT["grey"], ec=INK))
    ax.text(10.55, 1.2, "512", ha="center", fontsize=11)
    ax.text(5.5, -0.4, "каждая голова — своё внимание на кусочке длины 64; $W_O$ смешивает их находки",
            ha="center", fontsize=11)
    save(fig, "05-02-several-views.multihead.png")


# --- 5.3 sinusoid clock hands -----------------------------------------------------------------------
def sinusoid_clocks():
    d = 8
    speeds = [1 / (10000 ** (2 * i / d)) for i in range(d // 2)]
    positions = [0, 1, 2, 3, 10]
    fig, axes = plt.subplots(len(speeds), len(positions), figsize=(9, 7.4))
    for r, w in enumerate(speeds):
        for c, pos in enumerate(positions):
            ax = axes[r, c]
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-1.25, 1.25)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.add_patch(plt.Circle((0, 0), 1, fc="white", ec=GREY, lw=1))
            ang = pos * w
            # hand from the 12 o'clock position, clockwise: (sin, cos) as in the formula
            ax.plot([0, np.sin(ang)], [0, np.cos(ang)], color=[BLUE, ORANGE, GREEN, RED][r], lw=2.5)
            ax.plot(0, 0, "o", color=INK, ms=3)
            if r == 0:
                ax.set_title(f"позиция {pos}", fontsize=11)
            if c == 0:
                ax.text(-1.6, 0, f"стрелка {r + 1}\n" + f"{w:.3g}".replace(".", ",") + " рад\nза позицию", ha="right",
                        va="center", fontsize=9)
    fig.suptitle("Синусоидальная кодировка, d = 8: четыре стрелки — четыре пары (sin, cos)", fontsize=12)
    save(fig, "05-03-sinusoids.clocks.png")


# --- 5.4 residual stream -----------------------------------------------------------------------------
def residual_stream():
    fig, ax = canvas(7.5, 7.2, (-0.5, 7.5), (-0.6, 7.6))
    ax.add_patch(plt.Rectangle((1.0, 0.0), 0.5, 7.2, fc=LIGHT["blue"], ec=BLUE, lw=1.4))
    ax.text(1.25, -0.35, "эмбеддинг токена + позиция", ha="center", fontsize=10)
    ax.text(1.25, 7.45, "→ линейный слой → softmax", ha="center", fontsize=10)
    ax.text(0.15, 3.6, "поток\n(residual\nstream)", ha="center", va="center", fontsize=10, color=BLUE)
    parts = [(1.6, "внимание", LIGHT["orange"], "собирает с других токенов"),
             (3.6, "FFN", LIGHT["green"], "обрабатывает сам токен"),
             (5.6, "внимание", LIGHT["orange"], "следующий блок…")]
    for y, name, fc, note in parts:
        ax.add_patch(plt.Circle((1.25, y + 0.55), 0.22, fc="white", ec=INK, lw=1.4))
        ax.text(1.25, y + 0.55, "+", ha="center", va="center", fontsize=14, weight="bold")
        box(ax, 3.6, y, 2.0, 0.6, name, fc, fs=11)
        arrow(ax, 1.5, y - 0.4, 2.6, y - 0.05, color=GREY, lw=1.2)
        ax.text(1.95, y - 0.55, "читает", fontsize=9, color=GREY)
        arrow(ax, 3.6, y + 0.3, 1.5, y + 0.55, color=INK, lw=1.4, rad=0.25)
        ax.text(2.8, y + 0.78, "дописывает поправку", fontsize=9)
        ax.text(4.75, y, note, fontsize=10, va="center")
    ax.text(3.5, 7.0, "$x_{новый} = x + F(x)$: часть блока ничего не стирает", ha="left", fontsize=11)
    save(fig, "05-04-residual.stream.png")


if __name__ == "__main__":
    rnn_unrolled()
    lstm_conveyor()
    w = attention_heatmap()
    print("он→онегин", round(w[4, 0], 4))
    matrix_shapes()
    transformer_overview()
    multihead()
    sinusoid_clocks()
    residual_stream()
