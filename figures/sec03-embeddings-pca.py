"""Figure for course step 3.6.1: letter embeddings of the Bengio model on a plane (two principal components).

Usage: python figures/sec03-embeddings-pca.py OUT_DIR   (needs torch, about a minute on one CPU core)
Writes 01-what-model-learned.pca.png. The model and the training loop repeat notebooks/02c-neural-lm.ipynb
(context 3, embeddings of 16, 128 hidden, 6000 steps of 256 examples, seed 0), trained on data/onegin.txt,
chapters 1–7. Student-facing labels are Russian.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(0)

text = (Path(__file__).resolve().parent.parent / "data" / "onegin.txt").read_text(encoding="utf-8").lower()
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
train = text[: text.index("глава восьмая")]
ids = torch.tensor([stoi[c] for c in train])
X = torch.stack([ids[i : len(ids) - 3 + i] for i in range(3)], dim=1)
Y = ids[3:]


class BengioLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.E = nn.Embedding(len(vocab), 16)
        self.hidden = nn.Linear(3 * 16, 128)
        self.out = nn.Linear(128, len(vocab))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.tanh(self.hidden(self.E(x).flatten(1))))


torch.manual_seed(0)
model = BengioLM()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
for _ in range(6000):
    idx = torch.randint(0, len(X), (256,))
    loss = F.cross_entropy(model(X[idx]), Y[idx])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

letters = [c for c in vocab if "а" <= c <= "я" or c == "ё"]
vowels = set("аеёиоуыэюя")
M = model.E.weight.detach()[[stoi[c] for c in letters]]
M = M - M.mean(0)
_, _, Vt = torch.linalg.svd(M, full_matrices=False)
P = M @ Vt[:2].T

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(5, 5.6), dpi=200)
# Letters that nearly coincide are pushed apart just enough to be read.
pts = P.clone()
gap = 0.045 * float(pts.max() - pts.min())
for _ in range(200):
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            diff = pts[i] - pts[j]
            dist = float(diff.norm())
            if 1e-9 < dist < gap:
                shift = diff / dist * (gap - dist) / 2
                pts[i] += shift
                pts[j] -= shift
ax.scatter(pts[:, 0], pts[:, 1], s=1, alpha=0)
for c, (x, y) in zip(letters, pts.tolist()):
    vowel = c in vowels
    ax.text(x, y, c, ha="center", va="center", fontsize=15, color="#B01E1F" if vowel else "#15476E",
            fontweight="bold" if vowel else "normal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("Буквы на плоскости\nкрасные жирные — гласные", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "01-what-model-learned.pca.png", dpi=200, facecolor="white")
plt.close(fig)
print("wrote", OUT / "01-what-model-learned.pca.png")
