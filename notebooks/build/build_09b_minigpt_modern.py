import os
import sys
from nbutil import build, execute, outputs

PATH = "../09b-minigpt-modern.ipynb"
cells = [
("md", """
# Ваша мини-GPT, этап 2: блок как у Llama

Ноутбук к разделу 10 курса «LLM без магии». Это продолжение сквозного проекта: в разделе 7 вы собрали и обучили мини-GPT на «Онегине». Теперь заменим в её блоке три детали так, как это сделано в Llama:

- LayerNorm → **RMSNorm**;
- полносвязный слой с GELU → **SwiGLU**;
- таблица позиций → **RoPE** (поворот векторов запроса и ключа).

Обучим старую и новую модель одинаковое число шагов и сравним.

**Где запускать.** С видеокартой (Colab: «Среда выполнения → Сменить среду выполнения → T4 GPU») обе модели учатся по 4000 шагов. Без неё — по 800 шагов, это минут восемь на обе.
"""),
("code", """
import inspect, os, urllib.request
import torch

BASE = "https://kmsint.github.io/llm-course-materials"
if not os.path.exists("minigpt.py"):
    urllib.request.urlretrieve(f"{BASE}/minigpt/minigpt.py", "minigpt.py")
import minigpt

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = minigpt.Tokenizer()
train, test = minigpt.onegin_split(tok)
cfg = minigpt.DEFAULT_CFG
steps = 4000 if device == "cuda" else 800
print("Устройство:", device, "| шагов обучения:", steps)
"""),
("md", """
## 1. Три новые детали

Весь код модели лежит в файле `minigpt.py`. Классическая версия там та же, что в ноутбуке раздела 7, а флаг `modern=True` включает три замены. Посмотрим на них.
"""),
("code", """
print(inspect.getsource(minigpt.RMSNorm))
print(inspect.getsource(minigpt.SwiGLU))
print(inspect.getsource(minigpt.rope_angles))
print(inspect.getsource(minigpt.apply_rope))
"""),
("md", """
RoPE не добавляет к токену вектор позиции. Вместо этого внутри внимания каждая пара чисел запроса и ключа поворачивается на угол «позиция × скорость пары» — как стрелки в демке урока 10.4. Посмотрите, где это происходит: метод `forward` класса `CausalSelfAttention`, строчки с `self.rope`.

## 2. Сколько параметров
"""),
("code", """
classic = minigpt.MiniGPT(len(tok.vocab), **cfg).to(device)
modern = minigpt.MiniGPT(len(tok.vocab), **cfg, modern=True).to(device)
print(f"Классическая: {minigpt.n_params(classic):,}")
print(f"Современная:  {minigpt.n_params(modern):,}")
print(f"Таблица позиций классической: {classic.pos_emb.weight.numel():,}")
"""),
("md", """
Новая модель чуть меньше. Таблица позиций исчезла: позицию теперь несёт поворот, а у поворота нет обучаемых чисел. Ещё ушли сдвиги (bias) в линейных слоях и в нормализации — в Llama их тоже нет. А SwiGLU с шириной $\\frac{8}{3}d = 256$ вместо $4d = 384$ занимает ровно столько же, сколько старый FFN: три матрицы 96×256 против двух 96×384.

## 3. Гонка: одинаковые шаги, одинаковые данные

Обе модели начинают с одного и того же зерна случайности и видят одни и те же куски текста.
"""),
("code", """
torch.manual_seed(0)
classic = minigpt.MiniGPT(len(tok.vocab), **cfg).to(device)
print("Классическая модель (раздел 7):")
h_classic = minigpt.train(classic, train, steps, cfg, test=test)

torch.manual_seed(0)
modern = minigpt.MiniGPT(len(tok.vocab), **cfg, modern=True).to(device)
print("\\nСовременная модель (RMSNorm + SwiGLU + RoPE):")
h_modern = minigpt.train(modern, train, steps, cfg, test=test)

print(f"\\nPerplexity на 8-й главе: классическая {h_classic[-1][2]:.2f}, современная {h_modern[-1][2]:.2f}")
"""),
("md", """
При том же числе шагов новая модель предсказывает восьмую главу лучше. У нас на процессоре за 800 шагов вышло 11,3 у классической и 8,2 у новой. Особенно велика разница в начале: новая модель учится быстрее. Если учить обе по 4000 шагов, разрыв сокращается — 6,84 против 6,45, — но не исчезает. На моделях в миллиарды параметров эти же замены решают ещё и проблему устойчивости обучения (урок 10.1).

## 4. Текст длиннее, чем на обучении

Обе модели учились на кусках по 64 символа. Попробуем дать им куски по 128.
"""),
("code", """
for name, model in [("классическая", classic), ("современная", modern)]:
    for block in (64, 128):
        try:
            print(f"{name}, куски по {block}: perplexity {minigpt.perplexity(model, test, block=block):.2f}")
        except Exception as e:
            print(f"{name}, куски по {block}: ОШИБКА — {type(e).__name__}: {str(e)[:80]}")
"""),
("md", """
У классической модели таблица позиций — 64 строки, и для 65-го символа строки просто нет. Современной таблица не нужна: поворот можно посчитать для любой позиции. Но работать **хорошо** на длине, которую модель не видела, она не обязана: на таких позициях попадаются углы, которых не было на обучении. Как растянуть RoPE на длинный контекст, разберём в разделе 12.

## 5. Сохраните свою модель

Эта модель понадобится в разделах 11, 13 и 15. Скачайте файл к себе (панель «Файлы» слева → три точки → «Скачать»). Если не скачаете — в следующих ноутбуках можно взять нашу, обученную 4000 шагов.
"""),
("code", """
minigpt.save(modern, cfg, "minigpt-stage9.pt")
print(minigpt.generate(modern, tok, "мой дядя ", n=300))
"""),
("md", """
## 6. Попробуйте сами

- Включите только одну замену из трёх (например, RMSNorm, а FFN и позиции оставьте старыми) и посмотрите, сколько даёт каждая. Попросите ИИ-ассистента помочь добавить в `MiniGPT` три отдельных флага вместо одного.
- В `rope_angles` поменяйте `base` с 10 000 на 100 и сравните perplexity на кусках по 64 и по 128.
"""),
]
build(PATH, cells, colab_gpu=True)
if "--run" in sys.argv:
    nb = execute(PATH, timeout=1800, cwd=os.environ.get("NB_RUN_DIR", "."))
    for i, t in outputs(nb):
        print(f"[{i}]", t[:3000])
