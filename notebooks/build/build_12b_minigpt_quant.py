import os
import sys
import nbformat
from nbutil import build, execute, outputs

PATH = "../12b-minigpt-quant.ipynb"
cells = [
("md", """
# Ваша мини-GPT, этап 4: сжимаем квантованием

Ноутбук к разделу 13 курса «LLM без магии». Продолжаем сквозной проект: берём мини-GPT из раздела 10 и квантуем её веса — сначала в 8 бит, потом в 4, 3 и 2. Смотрим, сколько места экономим и насколько портится модель.

Видеокарта не нужна.
"""),
("code", """
import copy, os, urllib.request
import torch

BASE = "https://kmsint.github.io/llm-course-materials"
if not os.path.exists("minigpt.py"):
    urllib.request.urlretrieve(f"{BASE}/minigpt/minigpt.py", "minigpt.py")
import minigpt

torch.set_grad_enabled(False)
tok = minigpt.Tokenizer()
train, test = minigpt.onegin_split(tok)
# Если вы загрузили свой файл minigpt-stage9.pt из раздела 10 — возьмётся он. Иначе скачается наш.
model, cfg = minigpt.load("minigpt-stage9.pt")
print(f"Perplexity на 8-й главе без квантования: {minigpt.perplexity(model, test):.2f}")
"""),
("md", """
## 1. Квантование absmax, как в уроке 13.2

Берём группу весов, находим самое большое по модулю число и делаем его шагом линейки: оно переходит в наибольшее целое $2^{b-1}-1$. Остальные веса округляем до ближайшего деления. Для работы модели сразу превращаем целые обратно в дробные — так проще измерять качество, а ошибка та же, что у настоящего квантования.

Группа — это либо целая строка матрицы (одна шкала на 96 или 256 весов), либо кусок из 32 весов подряд, как в блоках GGUF (урок 13.5).
"""),
("md", """
### Ваша функция

Сердце этого ноутбука — квантование absmax **по группам**: список весов режется на куски по `group` чисел, и у каждого куска свой шаг. Это функция `quantize_groups(values, bits, group)`: она получает список чисел и возвращает их же, но уже квантованные и сразу восстановленные в дробные.

Напишите её сами — это задача «квантование по группам» ([урок, шаг 6](https://stepik.org/lesson/2777900/step/6?unit=2819156) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше. Таблица ниже считается ею.
"""),
("code", """
# импорты не нужны
Vector = list[float]   # псевдоним типа оставьте

# ↓↓↓ вставьте сюда свою функцию quantize_groups (вместо этой заготовки) ↓↓↓
def quantize_groups(values: Vector, bits: int, group: int) -> Vector:
    \"\"\"Квантовать absmax по группам и вернуть восстановленные числа.\"\"\"
    raise NotImplementedError
"""),
("code", """
# @title Наш вариант (раскройте, если не хотите писать сами)
def _our_quantize_groups(values: Vector, bits: int, group: int) -> Vector:
    qmax = 2 ** (bits - 1) - 1
    out = []
    for i in range(0, len(values), group):
        chunk = values[i:i + group]
        top = max(abs(v) for v in chunk)
        if top == 0:
            out += [0.0] * len(chunk)
            continue
        s = top / qmax
        out += [round(v / s) * s for v in chunk]
    return out

def _same_numbers(a: Vector, b: Vector) -> bool:
    try:
        return len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b))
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

_choose('quantize_groups', _our_quantize_groups,
        [([0.52, -1.27, 0.034, 0.9], 4, 2), ([0.08, 0.2, 0.1, 60.0], 4, 2), ([0.0, 0.0, 1.0, -1.0], 8, 2)],
        _same_numbers)
"""),
("code", """
def quantize(w: torch.Tensor, bits: int, group: int | None = None) -> torch.Tensor:
    # обёртка: матрица torch -> ваша функция на списке чисел -> матрица torch
    g = group or w.shape[-1]                          # группа: кусок из group весов или целая строка
    flat = quantize_groups(w.flatten().tolist(), bits, g)
    return torch.tensor(flat, dtype=w.dtype).reshape(w.shape)


def quantized_copy(model: torch.nn.Module, bits: int, group: int | None = None) -> torch.nn.Module:
    m = copy.deepcopy(model)
    for block in m.blocks:
        for layer in block.modules():
            if isinstance(layer, torch.nn.Linear):   # все матрицы внимания и FFN
                layer.weight.copy_(quantize(layer.weight, bits, group))
    return m


def size_kb(model: torch.nn.Module, bits: int, group: int | None = None) -> float:
    # квантованные веса: bits на число плюс 16-битная шкала на каждую группу; остальное — float32
    total = 0
    for name, p in model.named_parameters():
        if name.startswith("blocks") and p.dim() == 2:
            n_groups = p.numel() // group if group else p.shape[0]
            total += p.numel() * bits + n_groups * 16
        else:
            total += p.numel() * 32
    return total / 8 / 1024
"""),
("md", """
## 2. Таблица: размер против качества
"""),
("code", """
variants = [("float32", 32, None), ("int8, шкала на строку", 8, None),
            ("int4, шкала на строку", 4, None), ("int4, шкала на 32 веса", 4, 32),
            ("int3, шкала на строку", 3, None), ("int3, шкала на 32 веса", 3, 32),
            ("int2, шкала на строку", 2, None), ("int2, шкала на 32 веса", 2, 32)]
print(f"{'вариант':26} {'КБ':>7} {'perplexity':>11}")
for name, bits, group in variants:
    m = model if bits == 32 else quantized_copy(model, bits, group)
    kb = sum(p.numel() for p in model.parameters()) * 4 / 1024 if bits == 32 else size_kb(model, bits, group)
    print(f"{name:26} {kb:7.0f} {minigpt.perplexity(m, test):11.2f}")
"""),
("md", """
Посмотрите на три вещи.

1. **8 бит почти бесплатны**: веса блоков занимают вчетверо меньше, а perplexity та же.
2. **4 бита — тоже почти без потерь**, и размер группы здесь почти не важен. Шкала на каждые 32 веса стоит лишних 16 бит на группу — полбита на вес — и при 4 битах почти ничего не даёт. Причина в том, что у нашей маленькой модели нет выбросов: самый большой вес строки всего в несколько раз больше среднего. У больших моделей выбросы есть (урок 13.3), и для них группы обязательны.
3. **Ниже 4 бит всё решают группы.** При 3 битах шкала на строку уже заметно хуже, а при 2 битах на каждое число остаются три значения: −1, 0 и 1, умноженные на шкалу. С одной шкалой на всю строку почти все веса округляются в ноль, и модель разваливается. С шкалой на 32 веса она тоже сильно портится, но вдвое меньше. Это видно и у больших моделей: ниже 4 бит качество падает всё быстрее (урок 13.7).

## 3. Как пишет сжатая модель
"""),
("code", """
for name, bits, group in [("float32", 32, None), ("int4, шкала на 32 веса", 4, 32), ("int2, шкала на 32 веса", 2, 32)]:
    m = model if bits == 32 else quantized_copy(model, bits, group)
    print(f"--- {name} ---")
    print(minigpt.generate(m, tok, "мой дядя ", n=200, seed=1))
    print()
"""),
("md", """
## 4. Попробуйте сами

- Попробуйте группы по 8 и по 128 весов при 4 битах. Где золотая середина между размером и качеством?
- Квантуйте и таблицу эмбеддингов `tok_emb` (она же выходной слой — веса связаны). Модель портится сильнее или слабее, чем от квантования блоков?
"""),
]
nb = build(PATH, cells)
# the shared build() has no form-cell support: mark "Наш вариант" cells (Colab collapses them)
for c in nb.cells:
    if c.cell_type == "code" and c.source.startswith("# @title"):
        c.metadata["cellView"] = "form"
nbformat.write(nb, PATH)
if "--run" in sys.argv:
    nb = execute(PATH, timeout=1800, cwd=os.environ.get("NB_RUN_DIR", "."))
    for i, t in outputs(nb):
        print(f"[{i}]", t[:3000])
