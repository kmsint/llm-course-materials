# Ваша мини-GPT — the running project

One character-level GPT on «Евгений Онегин» that grows through the course:

| Stage | Notebook | What the student does |
|---|---|---|
| 7 | `notebooks/06b-mini-gpt.ipynb` | builds and trains the classic GPT-2-style model, saves `minigpt-stage6.pt` |
| 10 | `notebooks/09b-minigpt-modern.ipynb` | switches to RMSNorm + SwiGLU + RoPE (`modern=True`), races it against the classic one, saves `minigpt-stage9.pt` |
| 11 | `notebooks/10b-minigpt-kv-cache.ipynb` | writes a KV-cache, checks identical output, measures the speed-up |
| 13 | `notebooks/12b-minigpt-quant.ipynb` | quantises the weights (int8 / int4 / int3 / int2, per row vs groups of 32) |
| 15 | `notebooks/14b-minigpt-lora.ipynb` | fine-tunes with LoRA on `data/pushkin_tales.txt` |

- `minigpt.py` is downloaded by the notebooks from Pages. The classic model has exactly the layer names of notebook 06b, so a checkpoint saved there loads here (checked: identical logits).
- `minigpt-stage6.pt`, `minigpt-stage9.pt` — reference checkpoints for students who did not train on a GPU: 4000 steps, seed 0, default config; perplexity on chapter 8: 6.84 and 6.45. Rebuild with `python3 train_checkpoints.py` (needs `onegin.txt` in the working directory or network access).
- Changing `minigpt.py` or the checkpoints changes numbers quoted in course steps (sections 7, 10, 11, 13, 15) — re-run the notebooks and update the steps.
