import os
import sys
from nbutil import build, execute, outputs

PATH = "../06b-mini-gpt.ipynb"
cells = [
("md", """
# Мини-GPT на «Онегине»

Ноутбук к уроку 7.3 курса «LLM без магии».

Соберём из блоков раздела 6 маленький GPT — декодер-трансформер, который предсказывает следующий символ, — и обучим его на «Евгении Онегине». Токены здесь, как в разделе 2, — отдельные символы: так модели легко сравнивать между собой.

**Где запускать.** Лучше с видеокартой: в Colab выберите «Среда выполнения → Сменить среду выполнения → T4 GPU». Без видеокарты ноутбук тоже работает: модель та же, но он сделает вчетверо меньше шагов обучения, чтобы уложиться в 5–10 минут.
"""),
("code", """
import math, os, time, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_URL = "https://kmsint.github.io/llm-course-materials/data/onegin.txt"
if not os.path.exists("onegin.txt"):
    urllib.request.urlretrieve(DATA_URL, "onegin.txt")
text = open("onegin.txt", encoding="utf-8").read().lower()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
print("Устройство:", device)
"""),
("md", """
## 1. Данные: учимся на главах 1–7, проверяем на 8-й

Восьмую главу модель на обучении не увидит. По ней мы честно проверим, насколько хорошо модель предсказывает **новый** текст.
"""),
("code", """
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

split = text.index("глава восьмая")
train = torch.tensor(encode(text[:split]))
test = torch.tensor(encode(text[split:]))
print(f"Словарь: {len(vocab)} символов. Обучение: {len(train):,} символов, проверка: {len(test):,}")
"""),
("md", """
## 2. Точка отсчёта: биграммная модель

Для сравнения посчитаем perplexity биграммной модели из раздела 2 на той же восьмой главе. Чтобы невиданные пары не давали нулевую вероятность, добавим к каждому счётчику единицу (сглаживание из урока 2.5).
"""),
("code", """
V = len(vocab)
counts = torch.ones(V, V)
for a, b in zip(train[:-1].tolist(), train[1:].tolist()):
    counts[a, b] += 1
probs = counts / counts.sum(dim=1, keepdim=True)
nll = -torch.log(probs[test[:-1], test[1:]]).mean().item()
print(f"Биграммы: perplexity на 8-й главе = {math.exp(nll):.2f}")
"""),
("md", """
## 3. Модель

Всё как в разделе 6: эмбеддинги токенов и позиций → несколько блоков «внимание + полносвязный слой» с остаточными связями и LayerNorm → линейный слой в размер словаря. Причинная маска не даёт токену смотреть в будущее.

LayerNorm стоит **перед** вниманием и перед FFN, как в GPT-2 (почему так лучше — в разделе 10). Матрица выходного слоя — та же, что у эмбеддингов: этот трюк называется *связыванием весов* и экономит параметры, так сделано и в GPT-2.

### Ваша функция

Главная деталь, которая превращает трансформер в GPT, — **причинная маска**: таблица «какой токен на какой может смотреть». Без неё токен увидел бы то самое «следующее» слово, которое должен предсказать, и модель научилась бы просто списывать. Поэтому главная функция этого ноутбука — `causal_mask(T)`: таблица $T \\times T$ из `True`/`False`, где `True` в клетке `[i][j]` значит «токен `i` может смотреть на токен `j`». Каждый слой внимания ниже берёт маску из неё.

Напишите её сами — это задача «причинная маска» ([урок, шаг 2](https://stepik.org/lesson/2777857/step/2?unit=2819114) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
("code", """
# ↓↓↓ вставьте сюда свою функцию causal_mask (вместо этой заготовки) ↓↓↓
def causal_mask(T: int) -> list[list[bool]]:
    \"\"\"mask[i][j] — может ли токен i смотреть на токен j (True — может).\"\"\"
    raise NotImplementedError
"""),
("code", """
# @title Наш вариант (раскройте, если не хотите писать сами)
def _our_causal_mask(T: int) -> list[list[bool]]:
    # токен i видит себя и всех левее: j <= i
    return [[j <= i for j in range(T)] for i in range(T)]

def _same_mask(x: list[list[bool]], y: list[list[bool]]) -> bool:
    try:
        return [[bool(v) for v in row] for row in x] == [[bool(v) for v in row] for row in y]
    except Exception:
        return False

def _short(x: object, limit: int = 200) -> str:
    s = repr(x)
    return s if len(s) <= limit else s[:limit] + "…"

def _choose(name: str, ours, cases: list, same) -> None:
    \"\"\"Оставляет вашу функцию, если она совпала с нашей на примерах, иначе подставляет нашу.\"\"\"
    mine = globals().get(name)
    if mine is None:
        print(f"ℹ️ Функция {name} не найдена — используем наш вариант.")
    elif mine is ours:
        print("ℹ️ Сейчас используется наш вариант. Чтобы проверить свою функцию, сначала запустите ячейку с ней, потом эту.")
        return
    else:
        for args in cases:
            call = f"{name}({', '.join(map(repr, args))})"
            want = ours(*args)
            try:
                got = mine(*args)
            except NotImplementedError:
                print("ℹ️ Своя функция не вставлена — используем наш вариант.")
                break
            except Exception as e:
                print(f"✗ {call} упала с ошибкой {type(e).__name__}: {e}")
                print("  Используем наш вариант. Поправьте функцию, запустите её ячейку и эту ячейку снова.")
                break
            if not same(got, want):
                print(f"✗ {call}")
                print(f"  у вас:      {_short(got)}")
                print(f"  ожидалось: {_short(want)}")
                print("  Используем наш вариант. Поправьте функцию, запустите её ячейку и эту ячейку снова.")
                break
        else:
            print("✓ Ваша функция прошла проверку — дальше работает она.")
            return
    globals()[name] = ours

_choose('causal_mask', _our_causal_mask, [(1,), (3,), (4,)], _same_mask)
"""),
("code", """
# так выглядит маска для 5 токенов: строка — кто смотрит, столбец — на кого
for row in causal_mask(5):
    print("".join("█" if v else "·" for v in row))
"""),
("code", """
cfg = dict(n_layer=3, n_head=4, n_embd=96, block=64, batch=32, lr=3e-3, dropout=0.1)
# на видеокарте 4000 шагов занимают около минуты, на процессоре 1000 шагов — минут пять-десять
cfg["steps"] = 4000 if device == "cuda" else 1000
print(cfg)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block: int, dropout: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)   # Q, K и V одним умножением
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tensor(causal_mask(block)).bool())   # маска — ваша функция из раздела выше

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, C)
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, головы, T, размер головы)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(~self.mask[:T, :T], float("-inf"))   # будущее не видно
        att = self.drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, C)
        x = x + self.attn(self.ln1(x))   # остаточная связь
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, n_layer: int, n_head: int, n_embd: int, block: int, dropout: float, **_) -> None:
        super().__init__()
        self.block = block
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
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

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        T = idx.shape[1]
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        logits = self.head(self.ln_f(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


model = MiniGPT(len(vocab), **cfg).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Параметров: {n_params:,}")
"""),
("md", """
**Задание к уроку.** Сколько параметров у модели? Ответ — в выводе ячейки выше. Попробуйте получить то же число по формуле из урока 7.4: блок — это $12d^2 + 13d$, плюс эмбеддинги токенов и позиций и последний LayerNorm.

## 4. Обучение

На каждом шаге берём `batch` случайных кусков обучающего текста длиной `block` и учим модель предсказывать каждый следующий символ — во всех позициях сразу (урок 6.6).
"""),
("code", """
def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - cfg["block"] - 1, (cfg["batch"],))
    x = torch.stack([data[i : i + cfg["block"]] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + cfg["block"]] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def perplexity(data: torch.Tensor) -> float:
    # режем текст на куски длиной block и усредняем ошибку по всем символам
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(data) - 1, cfg["block"]):
        x = data[i : i + cfg["block"]]
        y = data[i + 1 : i + 1 + cfg["block"]]
        x = x[: len(y)]
        _, loss = model(x[None].to(device), y[None].to(device))
        total += loss.item() * len(y)
        n += len(y)
    model.train()
    return math.exp(total / n)


opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
t0 = time.time()
for step in range(cfg["steps"] + 1):
    if step % (cfg["steps"] // 5) == 0:
        print(f"шаг {step:5}: perplexity обучение {perplexity(train[:20000]):6.2f}, проверка {perplexity(test):6.2f}  ({time.time() - t0:.0f} с)")
    x, y = get_batch(train)
    _, loss = model(x, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
"""),
("md", """
Perplexity на восьмой главе должна опуститься заметно ниже, чем у биграмм. Модель смотрит на весь контекст в `block` символов, а не на одну букву, и при этом не запоминает каждый контекст отдельно, как n-граммы: похожие контексты дают похожие предсказания.

Для сравнения: простая RNN из раздела 4 за 1500 шагов доходила примерно до 7,4. На процессоре за 1000 шагов мини-GPT её ещё не догонит — трансформер на старте учится медленнее. С видеокартой за 4000 шагов он уходит ниже 7. Трансформеру нужно больше вычислений, но и отдача от них больше — об этом раздел 8.

Если perplexity на обучении продолжает падать, а на проверке начинает расти — модель **переобучается**: запоминает главы 1–7 вместо того, чтобы учиться языку. Для такой маленькой книги это быстро становится главной проблемой. Настоящие модели учат на триллионах токенов — об этом раздел 8.

## 5. Генерация

Как в демке из раздела 1: подаём текст, берём вероятности следующего символа, выбираем символ случайно по этим вероятностям, дописываем и повторяем.
"""),
("code", """
@torch.no_grad()
def generate(start: str = "\\n", n: int = 400, seed: int = 0) -> str:
    g = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    idx = torch.tensor([encode(start)], device=device)
    for _ in range(n):
        logits, _ = model(idx[:, -cfg["block"]:])
        p = F.softmax(logits[0, -1], dim=-1)
        nxt = torch.multinomial(p, 1, generator=g)
        idx = torch.cat([idx, nxt[None]], dim=1)
    model.train()
    return decode(idx[0].tolist())

print(generate("мой дядя "))
"""),
("md", """
Сравните с текстом биграммной модели из урока 2.2. После 1000 шагов на процессоре настоящих слов ещё немного, зато строки уже похожи на стихи по длине и ритму. После 4000 шагов на видеокарте настоящих слов заметно больше. Смысла всё ещё мало: модель маленькая, а книга одна.

## 6. Ваша мини-GPT: сохраните модель

Эта модель — начало сквозного проекта курса. В разделе 10 вы переделаете её блок по образцу Llama, в разделе 11 научите генерировать с KV-кэшем, в разделе 13 сожмёте квантованием, а в разделе 15 дообучите на сказках Пушкина. Код модели из этого ноутбука лежит в файле [`minigpt.py`](https://kmsint.github.io/llm-course-materials/minigpt/minigpt.py) — следующие ноутбуки берут его оттуда.

Сохраните обученные веса в файл и скачайте его к себе (в Colab: панель «Файлы» слева → три точки у файла → «Скачать»). Если не скачаете — не страшно: в следующих ноутбуках можно взять нашу модель, обученную 4000 шагов.
"""),
("code", """
torch.save({"cfg": dict(cfg, modern=False), "state": model.state_dict()}, "minigpt-stage6.pt")
print(f"Сохранено: minigpt-stage6.pt, {os.path.getsize('minigpt-stage6.pt') / 1e6:.1f} МБ")
"""),
("md", """
## 7. Попробуйте сами

- Увеличьте `n_layer` или `n_embd` и посмотрите, что станет с perplexity на проверке. Лучше или хуже? Почему?
- Уменьшите `block` до 8. Что станет с качеством?
- Попросите ИИ-ассистента объяснить строчку с `transpose` в `CausalSelfAttention` и нарисовать размеры тензоров.
"""),
]
build(PATH, cells, colab_gpu=True)
if "--run" in sys.argv:
    nb = execute(PATH, cwd=os.environ.get("NB_RUN_DIR", "."))   # where onegin.txt is cached
    for i, t in outputs(nb):
        print(f"[{i}]", t[:2500])
