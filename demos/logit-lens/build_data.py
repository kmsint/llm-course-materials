"""Precompute the logit-lens data for demos/logit-lens/index.html.

Run (CPU, one model at a time, shared machine):
  OMP_NUM_THREADS=1 timeout 1800 systemd-run --user --scope -p MemoryMax=4G \
    uv run --no-project --with torch --with transformers --with numpy python build_data.py

The lens code is the same as `lens()` in notebooks/06c-gpt2.ipynb: take the stream after
block k (hidden_states[k]), apply the final norm (except for the last block, where the model
already applied it), multiply by the output matrix, softmax. The notebook prints the top-1;
here we keep the top-5 and the probability of the model's final answer at every layer.
"""
import json
import pathlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)

EN = [
    "One, two, three, four,",  # the step's table
    "The Eiffel Tower is located in the city of",  # the step's second prompt
    "Monday, Tuesday, Wednesday,",
    "Two plus two equals",
    "Roses are red, violets are",
    "The sun rises in the",
]
RU = ["Раз, два, три, четыре,", "Столица Франции —", "Понедельник, вторник, среда,"]

MODELS = [
    ("gpt2", "GPT-2 small", EN, lambda m: m.transformer.ln_f),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", RU + EN, lambda m: m.model.norm),
]
TOP = 5


def run(prompt, model, tok, final_norm):
    ids = tok(prompt, return_tensors="pt").input_ids
    layers = []
    with torch.no_grad():
        hidden = model(ids, output_hidden_states=True).hidden_states
        probs_all = []
        for layer in range(1, len(hidden)):
            h = hidden[layer][0, -1]
            if layer < len(hidden) - 1:
                h = final_norm(h)
            probs_all.append(torch.softmax(model.lm_head(h).float(), dim=-1))
        answer = int(probs_all[-1].argmax())
        for probs in probs_all:
            p, i = probs.topk(TOP)
            layers.append(
                {
                    "top": [[tok.decode(int(a)), round(float(b), 4)] for a, b in zip(i, p)],
                    "answer_p": round(float(probs[answer]), 4),
                }
            )
    return {"prompt": prompt, "answer": tok.decode(answer), "layers": layers}


out = {"models": []}
for name, label, prompts, norm_of in MODELS:
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    res = [run(p, model, tok, norm_of(model)) for p in prompts]
    out["models"].append({"id": name, "label": label, "n_layers": len(res[0]["layers"]), "prompts": res})
    del model
# a .js file, not .json: fetch() of a sibling file does not work from file:// and the page is also opened that way
path = pathlib.Path(__file__).with_name("data.js")
path.write_text("window.LENS_DATA=" + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
print(path, path.stat().st_size, "bytes")
