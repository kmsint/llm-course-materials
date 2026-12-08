"""Build the word-vectors demo data.

Vocabulary: every word of data/onegin.txt that navec knows, plus extra-words.txt
(analogy material: royalty, capitals, family, animals, colours, verb forms).
Vectors: navec hudlit v1 (MIT, https://github.com/natasha/navec), 300 dims,
L2-normalised and stored as int8 (x * 127), so cosine = dot / 127^2.

Run from the repo root:
  curl -L -o /tmp/hudlit.tar https://storage.yandexcloud.net/natasha-navec/packs/navec_hudlit_v1_12B_500K_300d_100q.tar
  uv run --no-project --with navec python demos/word-vectors/build.py /tmp/hudlit.tar
"""
import json, re, sys
from pathlib import Path
import numpy as np
from navec import Navec

here = Path(__file__).parent
nv = Navec.load(sys.argv[1])
text = (here / "../../data/onegin.txt").read_text(encoding="utf-8").lower()
words = set(re.findall(r"[а-яё]+", text)) | set((here / "extra-words.txt").read_text(encoding="utf-8").split())
words = sorted(w for w in words if len(w) > 1 and w in nv)
m = np.array([nv[w] for w in words], dtype=np.float32)
m /= np.linalg.norm(m, axis=1, keepdims=True)
q = np.clip(np.round(m * 127), -127, 127).astype(np.int8)
(here / "vectors.bin").write_bytes(q.tobytes())
(here / "words.json").write_text(json.dumps({"dim": int(m.shape[1]), "words": words}, ensure_ascii=False), encoding="utf-8")
print(len(words), "words,", q.nbytes, "bytes")
