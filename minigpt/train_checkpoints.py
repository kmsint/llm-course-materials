"""Trains the reference checkpoints served from Pages (minigpt/minigpt-stage6.pt, minigpt-stage9.pt).

Same recipe as the notebooks' GPU path: 4000 AdamW steps, seed 0, DEFAULT_CFG. Students who could not
train on a GPU load these files instead of their own.
Run from this directory: python3 train_checkpoints.py
"""
import torch

import minigpt as m

torch.set_num_threads(2)
tok = m.Tokenizer()
train, test = m.onegin_split(tok)
cfg = m.DEFAULT_CFG
for name, modern in (("minigpt-stage6.pt", False), ("minigpt-stage9.pt", True)):
    torch.manual_seed(0)
    model = m.MiniGPT(len(tok.vocab), **cfg, modern=modern)
    m.train(model, train, 4000, cfg, test=test, log_every=500)
    m.save(model, cfg, name)
    print(name, "params", m.n_params(model), "test ppl", round(m.perplexity(model, test), 3))
