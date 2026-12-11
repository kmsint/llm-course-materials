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
def generate_naive(start, n):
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
def attention_with_cache(attn, x, cache, pos):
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


def forward_with_cache(ids, caches, pos):
    x = model.tok_emb(ids)
    for block, cache in zip(model.blocks, caches):
        x = x + attention_with_cache(block.attn, block.ln1(x), cache, pos)
        x = x + block.ffn(block.ln2(x))
    return model.head(model.ln_f(x))


def generate_cached(start, n):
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

## 4. Время на шаг: растёт или нет?
"""),
("code", """
import matplotlib.pyplot as plt

def step_times(cached, n=300):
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
