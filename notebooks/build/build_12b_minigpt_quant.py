import os
import sys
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
("code", """
def quantize(w, bits, group=None):
    qmax = 2 ** (bits - 1) - 1                       # 127 для 8 бит, 7 для 4 бит
    rows = w.reshape(-1, group) if group else w       # группа: строка или кусок из group весов
    scale = rows.abs().amax(dim=1, keepdim=True) / qmax
    q = torch.round(rows / scale).clamp(-qmax, qmax)  # вот они, целые числа
    return (q * scale).reshape(w.shape)               # обратно в дробные


def quantized_copy(model, bits, group=None):
    m = copy.deepcopy(model)
    for block in m.blocks:
        for layer in block.modules():
            if isinstance(layer, torch.nn.Linear):   # все матрицы внимания и FFN
                layer.weight.copy_(quantize(layer.weight, bits, group))
    return m


def size_kb(model, bits, group=None):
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
build(PATH, cells)
if "--run" in sys.argv:
    nb = execute(PATH, timeout=1800, cwd=os.environ.get("NB_RUN_DIR", "."))
    for i, t in outputs(nb):
        print(f"[{i}]", t[:3000])
