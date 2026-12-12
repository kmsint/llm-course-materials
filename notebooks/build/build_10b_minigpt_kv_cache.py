import os
import sys
from nbutil import build, execute, outputs

PATH = "../10b-minigpt-kv-cache.ipynb"
cells = [
("md", """
# Ваша мини-GPT, этап 3: KV-кэш своими руками

Ноутбук к уроку 11.2 курса «LLM без магии». Продолжаем сквозной проект: берём мини-GPT с блоком как у Llama из раздела 10 и учим её генерировать с KV-кэшем.

План: сначала генерация «как в демке раздела 1» — на каждом шаге модель заново читает весь текст. Потом напишем кэш: ключи и значения прошлых токенов сохраняем, а на каждом шаге считаем только новый токен. Проверим, что текст получается **тот же самый**, и замерим, во сколько раз быстрее.

Видеокарта не нужна.
"""),
("code", """
import math, os, time, urllib.request
import torch

BASE = "https://kmsint.github.io/llm-course-materials"
if not os.path.exists("minigpt.py"):
    urllib.request.urlretrieve(f"{BASE}/minigpt/minigpt.py", "minigpt.py")
import minigpt

torch.set_grad_enabled(False)   # здесь только генерируем, градиенты не нужны
tok = minigpt.Tokenizer()
# Если вы загрузили свой файл minigpt-stage9.pt из раздела 10 — возьмётся он. Иначе скачается наш.
model, cfg = minigpt.load("minigpt-stage9.pt")
print(f"Модель: {minigpt.n_params(model):,} параметров, modern={cfg['modern']}")
"""),
("md", """
## 1. Без кэша: каждый раз читаем всё

Чтобы сравнение было точным, выбираем самый вероятный символ (жадно, без случайности). Счётчик `reads` считает, сколько позиций модель пропустила через себя за всю генерацию.
"""),
("code", """
def generate_naive(start: str, n: int) -> tuple[str, int]:
    ids, reads = tok.encode(start), 0
    for _ in range(n):
        logits, _ = model(torch.tensor([ids]))   # весь текст заново
        reads += len(ids)
        ids.append(int(logits[0, -1].argmax()))
    return tok.decode(ids), reads
"""),
("md", """
## 2. С кэшем

Внимание из урока 11.2: для нового токена нужен его запрос $q$ и ключи $k$ и значения $v$ **всех** предыдущих токенов. Ключи и значения старых токенов не меняются — причинная маска не даёт им смотреть на новые. Значит, их можно один раз посчитать и сложить в кэш.

Ниже — тот же блок внимания, что в `minigpt.py`, но с кэшем. Сравните с методом `CausalSelfAttention.forward` в файле: отличаются три строчки.
"""),
("code", """
def attention_with_cache(attn: torch.nn.Module, x: torch.Tensor, cache: dict, pos: int) -> torch.Tensor:
    B, T, C = x.shape
    q, k, v = [attn.split_heads(t) for t in attn.qkv(x).split(C, dim=2)]
    # RoPE: новые токены стоят на позициях pos, pos+1, ...
    cos, sin = minigpt.rope_angles(C // attn.n_head, torch.arange(pos, pos + T))
    q, k = minigpt.apply_rope(q, cos, sin), minigpt.apply_rope(k, cos, sin)
    if cache:                                   # дописываем новые ключи и значения к сохранённым
        k = torch.cat([cache["k"], k], dim=2)
        v = torch.cat([cache["v"], v], dim=2)
    cache["k"], cache["v"] = k, v
    att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
    S = k.size(2)                               # сколько токенов уже в кэше, включая новые
    mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)   # новый токен видит всех старых
    att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
    y = (att @ v).transpose(1, 2).reshape(B, T, C)
    return attn.proj(y)


def forward_with_cache(ids: torch.Tensor, caches: list[dict], pos: int) -> torch.Tensor:
    x = model.tok_emb(ids)
    for block, cache in zip(model.blocks, caches):
        x = x + attention_with_cache(block.attn, block.ln1(x), cache, pos)
        x = x + block.ffn(block.ln2(x))
    return model.head(model.ln_f(x))


def generate_cached(start: str, n: int) -> tuple[str, int]:
    ids = tok.encode(start)
    caches = [{} for _ in model.blocks]                       # по кэшу на каждый слой
    logits = forward_with_cache(torch.tensor([ids]), caches, 0)   # prefill: промпт целиком
    reads = len(ids)
    for i in range(n):
        ids.append(int(logits[0, -1].argmax()))
        if i < n - 1:                                         # decode: только новый токен
            logits = forward_with_cache(torch.tensor([[ids[-1]]]), caches, len(ids) - 1)
            reads += 1
    return tok.decode(ids), reads
"""),
("md", """
## 3. Тот же текст? Во сколько раз быстрее?
"""),
("code", """
prompt, n = "мой дядя самых честных правил,\\n", 300

t0 = time.time(); text_naive, reads_naive = generate_naive(prompt, n); t_naive = time.time() - t0
t0 = time.time(); text_cached, reads_cached = generate_cached(prompt, n); t_cached = time.time() - t0

print("Тексты совпадают:", text_naive == text_cached)
print(f"Без кэша: {t_naive:.2f} с, модель прочитала {reads_naive:,} позиций")
print(f"С кэшем:  {t_cached:.2f} с, модель прочитала {reads_cached:,} позиций")
print(f"Ускорение: в {t_naive / t_cached:.1f} раза; позиций меньше в {reads_naive / reads_cached:.0f} раз")
print()
print(text_cached)
"""),
("md", """
Тексты совпадают символ в символ: кэш ничего не меняет в вычислениях, он только не повторяет их.

Позиций модель читает в сотню с лишним раз меньше, а время сокращается заметно скромнее. У каждого шага есть постоянные расходы — вызвать слои, выделить память, — которые не зависят от длины текста. У нашей крошечной модели они съедают большую часть времени. У настоящих моделей на видеокарте главный расход — чтение весов из памяти (урок 9.2), и кэш спасает именно от пересчёта прошлого.

Ещё заметьте, что случилось с текстом. Модель учили на кусках по 64 символа, а здесь текст в пять раз длиннее. Благодаря RoPE она не падает с ошибкой, но примерно после 64-го символа текст рассыпается в бессмыслицу: на таких позициях она никогда не училась. Обе версии рассыпаются одинаково — кэш тут ни при чём. Что с этим делают, разберём в разделе 12.

"""),
("md", """
### Ваша функция

Сердце кэша — одна функция: `attend_cached(q, k_new, v_new, keys, values)`. Она дописывает ключ и значение нового токена к кэшу одной головы внимания (списки `keys` и `values` — векторы всех прошлых токенов) и считает внимание запроса `q` ко **всему** кэшу, включая только что добавленный токен. Возвращает тройку: результат внимания и обновлённые `keys`, `values`.

Ниже мы запустим на ней декод-шаги настоящей модели. Функция работает на обычных списках Python, поэтому заметно медленнее тензорной версии выше — скорость мы замеряли там. Здесь проверяем другое: что текст получится тот же самый.

Напишите её сами — это задача «внимание нового токена с кэшем» ([урок, шаг 6](https://stepik.org/lesson/2777877/step/6?unit=2819134) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
("code", '''
import math   # импорты оставьте
Vector = list[float]   # псевдонимы типов оставьте
Matrix = list[list[float]]

# ↓↓↓ вставьте сюда свою функцию attend_cached (вместо этой заготовки) ↓↓↓
def attend_cached(q: Vector, k_new: Vector, v_new: Vector, keys: Matrix, values: Matrix) -> tuple[Vector, Matrix, Matrix]:
    """Дописать k_new, v_new в кэш и вернуть (внимание q ко всему кэшу, keys, values)."""
    raise NotImplementedError
'''),
("code", '''
# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_attend_cached(q: Vector, k_new: Vector, v_new: Vector, keys: Matrix, values: Matrix) -> tuple[Vector, Matrix, Matrix]:
    keys, values = keys + [k_new], values + [v_new]
    scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(len(q)) for k in keys]
    top = max(scores)
    w = [math.exp(sc - top) for sc in scores]
    total = sum(w)
    out = [0.0] * len(v_new)
    for wi, v in zip(w, values):
        for j, x in enumerate(v):
            out[j] += wi / total * x
    return out, keys, values

def _same_attend(x: tuple[Vector, Matrix, Matrix], y: tuple[Vector, Matrix, Matrix]) -> bool:
    """Сравниваем и результат внимания, и обновлённый кэш."""
    try:
        close = lambda a, b: len(a) == len(b) and all(abs(i - j) < 1e-9 for i, j in zip(a, b))
        return (close(x[0], y[0]) and len(x[1]) == len(y[1]) and len(x[2]) == len(y[2])
                and all(close(a, b) for a, b in zip(x[1] + x[2], y[1] + y[2])))
    except Exception:
        return False

def _short(x: object, limit: int = 200) -> str:
    s = repr(x)
    return s if len(s) <= limit else s[:limit] + "…"

def _choose(name: str, ours, cases: list, same) -> None:
    """Оставляет вашу функцию, если она совпала с нашей на примерах, иначе подставляет нашу."""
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

_choose('attend_cached', _our_attend_cached, [
    ([1.0, 0.0], [0.0, 1.0], [5.0, 6.0], [], []),
    ([1.0, 2.0], [0.5, 0.5], [0.0, 10.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0, 4.0]]),
    ([30.0, 40.0], [3.0, 4.0], [1.0, 1.0], [[-3.0, -4.0], [6.0, 8.0]], [[0.0, 0.0], [5.0, 5.0]]),
], _same_attend)
'''),
("code", '''
def rotated_qkv(attn: torch.nn.Module, x: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q, k, v одного токена на позиции pos (после RoPE), формы (голов, размер головы)."""
    B, T, C = x.shape
    q, k, v = [attn.split_heads(t) for t in attn.qkv(x).split(C, dim=2)]
    cos, sin = minigpt.rope_angles(C // attn.n_head, torch.arange(pos, pos + T))
    return minigpt.apply_rope(q, cos, sin)[0, :, 0], minigpt.apply_rope(k, cos, sin)[0, :, 0], v[0, :, 0]

def attention_with_my_cache(attn: torch.nn.Module, x: torch.Tensor, cache: dict, pos: int) -> torch.Tensor:
    if x.size(1) > 1:             # prefill: считаем на тензорах, а ключи и значения кладём в списки
        tmp = {}
        y = attention_with_cache(attn, x, tmp, pos)
        cache["keys"] = tmp["k"][0].tolist()      # [голова][токен][размер головы]
        cache["values"] = tmp["v"][0].tolist()
        return y
    q, k, v = rotated_qkv(attn, x, pos)           # decode: один новый токен
    outs = []
    for h in range(attn.n_head):
        out, cache["keys"][h], cache["values"][h] = attend_cached(
            q[h].tolist(), k[h].tolist(), v[h].tolist(), cache["keys"][h], cache["values"][h])
        outs.append(out)
    return attn.proj(torch.tensor(outs, dtype=x.dtype).reshape(1, 1, -1))

def generate_with_my_cache(start: str, n: int) -> str:
    ids = tok.encode(start)
    caches = [{} for _ in model.blocks]

    def forward(new_ids: list[int], pos: int) -> torch.Tensor:
        x = model.tok_emb(torch.tensor([new_ids]))
        for block, cache in zip(model.blocks, caches):
            x = x + attention_with_my_cache(block.attn, block.ln1(x), cache, pos)
            x = x + block.ffn(block.ln2(x))
        return model.head(model.ln_f(x))

    logits = forward(ids, 0)
    for i in range(n):
        ids.append(int(logits[0, -1].argmax()))
        if i < n - 1:
            logits = forward([ids[-1]], len(ids) - 1)
    return tok.decode(ids)

n_check = 100
text_mine = generate_with_my_cache(prompt, n_check)
print("Ваш кэш даёт тот же текст, что и тензорный:", text_mine == generate_cached(prompt, n_check)[0])
'''),
("md", """
Если напечатано `True`, то каждый шаг декода, который считала ваша функция, дал тот же символ, что и тензорный код выше.

## 4. Время на шаг: растёт или нет?
"""),
("code", """
import matplotlib.pyplot as plt

def step_times(cached: bool, n: int = 300) -> list[float]:
    ids = tok.encode(prompt)
    caches = [{} for _ in model.blocks]
    logits = forward_with_cache(torch.tensor([ids]), caches, 0)
    times = []
    for _ in range(n):
        ids.append(int(logits[0, -1].argmax()))
        t0 = time.perf_counter()
        if cached:
            logits = forward_with_cache(torch.tensor([[ids[-1]]]), caches, len(ids) - 1)
        else:
            logits, _ = model(torch.tensor([ids]))
        times.append((time.perf_counter() - t0) * 1000)
    return times

plt.figure(figsize=(7, 3.5))
plt.plot(step_times(False), label="без кэша")
plt.plot(step_times(True), label="с кэшем")
plt.xlabel("номер шага генерации"); plt.ylabel("мс на шаг"); plt.legend(); plt.grid(alpha=0.3)
plt.show()
"""),
("md", """
Без кэша время шага растёт вместе с длиной текста: каждый шаг перечитывает всё. С кэшем шаг почти не дорожает — растёт только кэш, а с ним время на внимание к нему. Именно поэтому кэш занимает память, которую мы считали в уроке 11.3.

## 5. Попробуйте сами

- Допишите в конец `generate_cached` строчку `print(sum(c["k"].numel() + c["v"].numel() for c in caches) * 4, "байт")` — это размер кэша в float32. Сходится с формулой из урока 11.3?
- Попросите ИИ-ассистента добавить в `generate_cached` случайный выбор символа вместо жадного и проверьте, что при одинаковом зерне тексты по-прежнему совпадают.
"""),
]
build(PATH, cells)
if "--run" in sys.argv:
    nb = execute(PATH, timeout=1800, cwd=os.environ.get("NB_RUN_DIR", "."))
    for i, t in outputs(nb):
        print(f"[{i}]", t[:3000])
