"""Precompute the next-token data for demos/sampling/index.html (the `const DATA = ...;` line).

Run (CPU, shared machine; offline works if gpt2 is in the HF cache):
  OMP_NUM_THREADS=1 timeout 1800 systemd-run --user --scope -p MemoryMax=4G \
    uv run --no-project --with torch --with transformers --with numpy python build_data.py [--check]

Per prompt, the structure the page reads:
  top   the 300 highest raw logits of GPT-2 small at the last position, [token, logit], descending;
        the page draws the first 12 as bars and treats the other 288 as single tokens too
  tail  the remaining vocab - 300 tokens as a histogram over the logit rounded to 0.05, [logit, count],
        descending; the page treats each bin as `count` tokens with the same logit
  vocab 50257, only for the "ещё N" label
Raw logits are stored as is: softmax is applied in the page (after temperature).

--check does not write: it rebuilds DATA and compares it with the line committed in index.html
(same tokens, logits within 1e-3, at most TAIL_TOLERANCE tail tokens in a different bin) for every prompt already there.
"""
import json
import pathlib
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)

# The first two are the original prompts (flat distributions, top-1 under ~11%); the page opens on the first.
# The last two are confident ones: top-1 holds about 80-85% of the whole vocabulary.
PROMPTS = [
    "Once upon a time, there was a",
    "The capital of France is",
    "import numpy as",
    "Monday, Tuesday, Wednesday,",
]
N_TOP = 300
BIN = 0.05
TAIL_TOLERANCE = 25  # tokens of ~50k, about 0.05%
HTML = pathlib.Path(__file__).with_name("index.html")
LINE = re.compile(r"^const DATA = (.*);$", re.M)


def build() -> dict:
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    data = {}
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            logits = model(ids).logits[0, -1].double()
        vals, idx = logits.topk(N_TOP)
        top = [[tok.decode(int(i)), round(float(v), 4)] for v, i in zip(vals, idx)]
        rest = logits[~torch.isin(torch.arange(len(logits)), idx)]
        bins: dict[float, int] = {}
        for x in rest.tolist():
            b = round(round(x / BIN) * BIN, 2)
            bins[b] = bins.get(b, 0) + 1
        tail = [[b, c] for b, c in sorted(bins.items(), reverse=True)]
        data[prompt] = {"top": top, "tail": tail, "vocab": len(logits)}
        p = torch.softmax(logits, 0)
        print(f"{prompt!r}: top-1 {top[0][0]!r} p={float(p.max()):.3f}")
    return data


def compare(new: dict, old: dict) -> list[str]:
    bad = []
    for k, o in old.items():
        n = new.get(k)
        if n is None:
            bad.append(f"missing prompt {k!r}")
            continue
        if n["vocab"] != o["vocab"]:
            bad.append(f"{k!r}: vocab")
        if [t for t, _ in n["top"]] != [t for t, _ in o["top"]]:
            bad.append(f"{k!r}: top tokens differ")
        d = max(abs(a[1] - b[1]) for a, b in zip(n["top"], o["top"]))
        if d > 1e-3:
            bad.append(f"{k!r}: max top logit diff {d}")
        # A token sitting on a bin edge can fall into the neighbouring bin when the logits move by ~1e-4
        # (BLAS and thread count change the last digits), so bins are compared by L1 distance, not equality.
        on, oo = dict(map(tuple, n["tail"])), dict(map(tuple, o["tail"]))
        moved = sum(abs(on.get(b, 0) - oo.get(b, 0)) for b in set(on) | set(oo)) // 2
        if moved > TAIL_TOLERANCE:
            bad.append(f"{k!r}: {moved} tail tokens in other bins")
        print(f"{k!r}: max top logit diff {d:.2g}, tail tokens in a neighbouring bin: {moved}")
    return bad


if __name__ == "__main__":
    html = HTML.read_text()
    old = json.loads(LINE.search(html).group(1))
    new = build()
    bad = compare(new, old)
    if "--check" in sys.argv:
        sys.exit("MISMATCH: " + "; ".join(bad) if bad else 0)
    if bad:
        sys.exit("regenerated data does not match the committed prompts, not writing: " + "; ".join(bad))
    # Prompts already in the page keep their committed numbers (the regenerated ones agree within rounding);
    # only new prompts are taken from this run.
    new = {k: old.get(k, v) for k, v in new.items()}
    blob = json.dumps(new, ensure_ascii=False, separators=(", ", ": "))
    HTML.write_text(LINE.sub(lambda m: "const DATA = " + blob + ";", html, count=1))
    print("written", len(blob), "bytes")
