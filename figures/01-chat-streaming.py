"""Animated GIF of a chat answer streaming token by token (course step 1.2.2 «Что мы видим снаружи»).

A neutral chat window with no product branding: the user's question, then the answer appears one
token at a time. The tokens come from tiktoken's o200k_base (the GPT-4o tokenizer), so the pieces
are real ones. Faint alternating highlights show where one token ends and the next begins; the
step's caption explains them, and tokens proper are introduced in the next step (1.2.3).

A real chat streams tens of tokens per second and repaints in bursts, which is too fast to see
single tokens (the author's screen recording came out useless). The GIF runs at ~5 tokens/s.

The layout is computed once for the final text, so lines never re-wrap while the answer grows.

Run: uv run --no-project --with pillow --with tiktoken python figures/01-chat-streaming.py OUT.gif [--font PATH]
"""
import argparse
import random
from pathlib import Path

import tiktoken
from PIL import Image, ImageDraw, ImageFont

QUESTION = (
    "Объясни, как ты придумываешь ответ, если бы ты был поваром, который готовит блюдо "
    "по одной ложке и не знает, что положит следующим"
)
ANSWER = (
    "Представьте повара, который не видит рецепта. Он смотрит в кастрюлю, пробует то, "
    "что уже получилось, и решает, какую ложку добавить сейчас. Положил, попробовал, "
    "думает над следующей.\n"
    "Так и я: смотрю на ваш вопрос и на слова, которые уже написал, и выбираю следующий "
    "кусочек текста. Каким выйдет блюдо целиком, я заранее не знаю. Оно складывается "
    "ложка за ложкой."
)

WIDTH = 800
PAD = 32
FONT_SIZE = 20
LINE_H = 32
PARA_GAP = 14
BUBBLE_PAD_X, BUBBLE_PAD_Y = 18, 12
BUBBLE_MAX = int(WIDTH * 0.72)
GAP_AFTER_QUESTION = 28

BG = (255, 255, 255)
TEXT = (32, 33, 36)
BUBBLE = (240, 240, 242)
CARET = (120, 120, 128)
# Two faint tints, alternating token by token: adjacent tokens touch, so only the colour change marks the border.
TINTS = [(222, 235, 255), (255, 236, 204)]

# Timing, ms. Jitter is seeded so the GIF is reproducible byte for byte.
QUESTION_HOLD = 1200
THINK = 900
TOKEN_MS = (130, 250)
FINAL_HOLD = 4000
SEED = 7

DEFAULT_FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"


def wrap(text, font, max_w):
    """Greedy word wrap. Returns [(start, end)] char ranges of lines; the space a line breaks at belongs to no line."""
    lines, start = [], 0
    while start < len(text):
        end = start
        while True:
            nxt = text.find(" ", end + 1)
            nxt = len(text) if nxt == -1 else nxt
            if end > start and font.getlength(text[start:nxt]) > max_w:
                break
            end = nxt
            if end == len(text):
                break
        lines.append((start, end))
        start = end + 1
    return lines


def layout_answer(font, x0, y0, max_w):
    """Per char of ANSWER: (x_left, x_right, line_y) or None for newlines and wrap spaces; plus lines and bottom y."""
    boxes = [None] * len(ANSWER)
    lines, y, offset = [], y0, 0
    for para in ANSWER.split("\n"):
        for s, e in wrap(para, font, max_w):
            gs, ge = offset + s, offset + e
            for i in range(gs, ge):
                left = x0 + font.getlength(ANSWER[gs:i])
                boxes[i] = (left, x0 + font.getlength(ANSWER[gs:i + 1]), y)
            lines.append((gs, ge, y))
            y += LINE_H
        offset += len(para) + 1
        y += PARA_GAP
    return boxes, lines, y - PARA_GAP


def token_spans():
    enc = tiktoken.get_encoding("o200k_base")
    ids = enc.encode(ANSWER)
    text, starts = enc.decode_with_offsets(ids)
    assert text == ANSWER
    ends = starts[1:] + [len(ANSWER)]
    # A char split over several byte tokens gives empty spans: those tokens show nothing new on screen.
    return [(s, e) for s, e in zip(starts, ends) if e > s], len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--font", default=DEFAULT_FONT)
    args = ap.parse_args()
    font = ImageFont.truetype(args.font, FONT_SIZE)

    q_lines = wrap(QUESTION, font, BUBBLE_MAX - 2 * BUBBLE_PAD_X)
    q_w = max(font.getlength(QUESTION[s:e]) for s, e in q_lines) + 2 * BUBBLE_PAD_X
    q_h = len(q_lines) * LINE_H + 2 * BUBBLE_PAD_Y
    q_box = (WIDTH - PAD - q_w, PAD, WIDTH - PAD, PAD + q_h)

    a_x0, a_y0 = PAD, PAD + q_h + GAP_AFTER_QUESTION
    boxes, a_lines, a_bottom = layout_answer(font, a_x0, a_y0, WIDTH - 2 * PAD)
    height = int(a_bottom + PAD)
    spans, n_ids = token_spans()

    def frame(n_tokens, caret):
        im = Image.new("RGB", (WIDTH, height), BG)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle(q_box, radius=18, fill=BUBBLE)
        for k, (s, e) in enumerate(q_lines):
            d.text((q_box[0] + BUBBLE_PAD_X, q_box[1] + BUBBLE_PAD_Y + k * LINE_H + 2), QUESTION[s:e], font=font, fill=TEXT)
        if n_tokens is None:
            return im
        shown = spans[n_tokens - 1][1] if n_tokens else 0
        for t, (s, e) in enumerate(spans[:n_tokens]):
            # One rectangle per line the token touches (a token never spans a wrap, but keep it general).
            by_line = {}
            for b in boxes[s:e]:
                if b is not None:
                    l, r, y = b
                    pl, pr = by_line.get(y, (l, r))
                    by_line[y] = (min(pl, l), max(pr, r))
            for y, (l, r) in by_line.items():
                d.rectangle((l, y + 3, r - 1, y + LINE_H - 3), fill=TINTS[t % 2])
        for s, e, y in a_lines:
            if s < shown:
                d.text((a_x0, y + 2), ANSWER[s:min(e, shown)], font=font, fill=TEXT)
        if caret:
            last = next((b for b in reversed(boxes[:shown]) if b is not None), None)
            cx, cy = (last[1] + 3, last[2]) if last else (a_x0, a_y0)
            d.rectangle((cx, cy + 6, cx + 9, cy + LINE_H - 6), fill=CARET)
        return im

    rng = random.Random(SEED)
    frames = [(frame(None, False), QUESTION_HOLD), (frame(0, True), THINK)]
    for n in range(1, len(spans) + 1):
        frames.append((frame(n, True), rng.randint(*TOKEN_MS)))
    frames.append((frame(len(spans), False), FINAL_HOLD))

    # One shared palette (taken from a frame that has every colour, caret included) so colours never flicker between frames.
    pal = frame(len(spans), True).quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im, _ in frames]
    out = Path(args.out)
    images[0].save(out, save_all=True, append_images=images[1:], duration=[ms for _, ms in frames], loop=0, optimize=False)

    total = sum(ms for _, ms in frames) / 1000
    print(f"{out}: {WIDTH}x{height}, {n_ids} tokens ({len(spans)} visible steps), "
          f"{len(ANSWER) / n_ids:.1f} chars/token, {total:.1f} s, {out.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
