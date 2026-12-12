"""Мини-GPT курса «LLM без магии»: одна модель, которая растёт от раздела к разделу.

Раздел 7 — классический GPT (как GPT-2): LayerNorm, GELU-FFN, обучаемые позиции.
Раздел 10 — современный блок (как Llama): RMSNorm, SwiGLU, RoPE — флаг modern=True.
Разделы 11, 13, 15 берут обученную модель отсюда и добавляют KV-кэш, квантование и LoRA
прямо в своих ноутбуках.

Код классической модели совпадает с ноутбуком 06b-mini-gpt строка в строку (те же имена
слоёв), поэтому модель, обученную там, можно загрузить сюда.
"""
import math
import os
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_URL = "https://kmsint.github.io/llm-course-materials"

# Настройки по умолчанию — те же, что в ноутбуке 06b.
DEFAULT_CFG = dict(n_layer=3, n_head=4, n_embd=96, block=64, batch=32, lr=3e-3, dropout=0.1)
Cfg = dict[str, float]   # тип словаря настроек, как у DEFAULT_CFG


# ---------------------------------------------------------------- данные

def load_text(name: str = "onegin") -> str:
    """Скачивает корпус с сайта курса (один раз) и возвращает его в нижнем регистре."""
    fname = f"{name}.txt"
    if not os.path.exists(fname):
        urllib.request.urlretrieve(f"{BASE_URL}/data/{fname}", fname)
    return open(fname, encoding="utf-8").read().lower()


class Tokenizer:
    """Посимвольный токенизатор из раздела 2. Словарь всегда строится по «Онегину»,
    чтобы все модели проекта понимали одни и те же номера символов."""

    def __init__(self, text: str | None = None) -> None:
        text = text if text is not None else load_text("onegin")
        self.vocab = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def onegin_split(tok: Tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Главы 1–7 — обучение, глава 8 — проверка (как в 06b)."""
    text = load_text("onegin")
    split = text.index("глава восьмая")
    return torch.tensor(tok.encode(text[:split])), torch.tensor(tok.encode(text[split:]))


# ---------------------------------------------------------------- раздел 10: детали современного блока

class RMSNorm(nn.Module):
    """Делим вектор на его «средний размер» (корень из среднего квадрата) и умножаем
    на обучаемый масштаб. В отличие от LayerNorm, среднее не вычитаем и сдвига нет."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class SwiGLU(nn.Module):
    """FFN с вентилем: down(silu(gate(x)) * up(x)). Ширина 8/3·d вместо 4·d, чтобы
    при трёх матрицах вместо двух число параметров осталось примерно тем же."""

    def __init__(self, d: int, dropout: float) -> None:
        super().__init__()
        hidden = int(8 * d / 3)
        self.gate = nn.Linear(d, hidden, bias=False)   # W1 в статье, gate_proj в Llama
        self.up = nn.Linear(d, hidden, bias=False)     # W3, up_proj
        self.down = nn.Linear(hidden, d, bias=False)   # W2, down_proj
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


def rope_angles(head_dim: int, positions: torch.Tensor, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Углы поворота для RoPE: у пары номер i скорость base**(-2i/head_dim),
    угол = позиция × скорость. Возвращает cos и sin формы (len(positions), head_dim/2)."""
    speeds = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = positions.float()[:, None] * speeds[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Поворачиваем каждую пару чисел (x1, x2) вектора на свой угол.
    x: (..., T, head_dim), cos/sin: (T, head_dim/2)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


# ---------------------------------------------------------------- модель

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block: int, dropout: float, rope: bool = False) -> None:
        super().__init__()
        self.n_head = n_head
        self.rope = rope
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=not rope)   # Q, K и V одним умножением
        self.proj = nn.Linear(n_embd, n_embd, bias=not rope)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block, block)).bool())

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        return x.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = [self.split_heads(t) for t in self.qkv(x).split(C, dim=2)]
        if self.rope:
            cos, sin = rope_angles(C // self.n_head, torch.arange(start_pos, start_pos + T, device=x.device))
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        mask = torch.tril(torch.ones(T, T, device=x.device)).bool() if T > self.mask.size(0) else self.mask[:T, :T]
        att = att.masked_fill(~mask, float("-inf"))   # будущее не видно
        att = self.drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block: int, dropout: float, modern: bool = False) -> None:
        super().__init__()
        Norm = RMSNorm if modern else nn.LayerNorm
        self.ln1 = Norm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block, dropout, rope=modern)
        self.ln2 = Norm(n_embd)
        if modern:
            self.ffn = SwiGLU(n_embd, dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout)
            )

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), start_pos)   # остаточная связь
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, n_layer: int, n_head: int, n_embd: int, block: int, dropout: float, modern: bool = False, **_) -> None:
        super().__init__()
        self.block = block
        self.modern = modern
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        # у современной модели позиции живут в повороте RoPE, отдельной таблицы позиций нет
        self.pos_emb = None if modern else nn.Embedding(block, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block, dropout, modern) for _ in range(n_layer)])
        self.ln_f = RMSNorm(n_embd) if modern else nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight   # связывание весов
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        # маленькие начальные веса, как в GPT-2: иначе первые предсказания слишком «уверенные»
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
        T = idx.shape[1]
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(start_pos, start_pos + T, device=idx.device))
        x = self.drop(x)
        for b in self.blocks:
            x = b(x, start_pos)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def n_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------- обучение, оценка, генерация

def get_batch(data: torch.Tensor, block: int, batch: int, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block - 1, (batch,))
    x = torch.stack([data[i : i + block] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def perplexity(model: MiniGPT, data: torch.Tensor, block: int | None = None) -> float:
    """Режем текст на куски длиной block и усредняем ошибку по всем символам."""
    block = block or model.block
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(data) - 1, block):
        x = data[i : i + block]
        y = data[i + 1 : i + 1 + block]
        x = x[: len(y)]
        _, loss = model(x[None].to(device), y[None].to(device))
        total += loss.item() * len(y)
        n += len(y)
    model.train(was_training)
    return math.exp(total / n)


def train(model: MiniGPT, data: torch.Tensor, steps: int, cfg: Cfg, test: torch.Tensor | None = None, log_every: int | None = None, params: list[nn.Parameter] | None = None, seed: int = 0) -> list[tuple[int, float, float]]:
    """Обучение AdamW на случайных кусках data. Возвращает список (шаг, ppl обучения, ppl проверки)."""
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    params = [p for p in (params or model.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    log_every = log_every or max(steps // 5, 1)
    history, t0 = [], time.time()
    model.train()
    for step in range(steps + 1):
        if step % log_every == 0 or step == steps:
            row = (step, perplexity(model, data[:20000]), perplexity(model, test) if test is not None else float("nan"))
            history.append(row)
            print(f"шаг {step:5}: perplexity обучение {row[1]:6.2f}, проверка {row[2]:6.2f}  ({time.time() - t0:.0f} с)")
        if step == steps:
            break
        x, y = get_batch(data, cfg["block"], cfg["batch"], device)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return history


@torch.no_grad()
def generate(model: MiniGPT, tok: Tokenizer, start: str = "\n", n: int = 300, seed: int = 0, greedy: bool = False) -> str:
    """Наивная генерация, как в демке раздела 1: на каждом шаге модель заново читает
    последние block символов целиком."""
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    was_training = model.training
    model.eval()
    idx = torch.tensor([tok.encode(start)], device=device)
    for _ in range(n):
        logits, _ = model(idx[:, -model.block :])
        p = F.softmax(logits[0, -1], dim=-1)
        nxt = p.argmax(-1, keepdim=True) if greedy else torch.multinomial(p, 1, generator=g)
        idx = torch.cat([idx, nxt[None]], dim=1)
    model.train(was_training)
    return tok.decode(idx[0].tolist())


# ---------------------------------------------------------------- сохранение

def save(model: MiniGPT, cfg: Cfg, path: str) -> None:
    torch.save({"cfg": dict(cfg, modern=model.modern), "state": model.state_dict()}, path)


def load(path_or_name: str, vocab_size: int | None = None, device: str | torch.device = "cpu") -> tuple[MiniGPT, Cfg]:
    """Загружает модель из файла. Если файла нет, а имя — одна из наших контрольных точек
    (например, "minigpt-stage9.pt"), скачивает её с сайта курса."""
    if not os.path.exists(path_or_name):
        urllib.request.urlretrieve(f"{BASE_URL}/minigpt/{os.path.basename(path_or_name)}", path_or_name)
    ckpt = torch.load(path_or_name, map_location=device)
    cfg = ckpt["cfg"]
    vocab_size = vocab_size or ckpt["state"]["tok_emb.weight"].shape[0]
    model = MiniGPT(vocab_size, **cfg).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, cfg
