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

"""),
("md", """
### Ваша функция

Из трёх замен самая короткая — **RMSNorm**, и на ней легко проверить себя: функция `rms_norm(x, weight, eps)` делит вектор на корень из среднего квадрата и умножает на обучаемый масштаб. Ниже мы подставим её внутрь уже обученной современной модели вместо `minigpt.RMSNorm` и посмотрим, что perplexity не изменилась.

В задаче функция работает с обычными списками чисел (один вектор); ноутбук сам превратит тензор в список строк и обратно.

Напишите её сами — это задача «RMSNorm одного вектора» ([урок, шаг 4](https://stepik.org/lesson/2777872/step/4?unit=2819129) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
("code", '''
import math   # импорты оставьте
Vector = list[float]   # псевдоним типа оставьте

# ↓↓↓ вставьте сюда свою функцию rms_norm (вместо этой заготовки) ↓↓↓
def rms_norm(x: Vector, weight: Vector, eps: float = 1e-6) -> Vector:
    """x / sqrt(mean(x**2) + eps) * weight для одного вектора-списка."""
    raise NotImplementedError
'''),
("code", '''
# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_rms_norm(x: Vector, weight: Vector, eps: float = 1e-6) -> Vector:
    rms = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v / rms * w for v, w in zip(x, weight)]

def _same_vec(x: Vector, y: Vector) -> bool:
    try:
        return len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in zip(x, y))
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

_choose('rms_norm', _our_rms_norm, [([3.0, 4.0], [1.0, 1.0]), ([1.0, -2.0, 3.0, 0.5], [2.0, 0.5, 1.0, -1.0]), ([0.5, -0.5, 1.0], [1.0, 1.0, 1.0], 0.5)], _same_vec)
'''),
("code", '''
def rms_norm_t(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Ваша rms_norm работает с одним вектором-списком: режем тензор на строки и собираем обратно."""
    w = weight.detach().cpu().tolist()
    rows = x.reshape(-1, x.shape[-1]).tolist()
    return torch.tensor([rms_norm(r, w, eps) for r in rows], dtype=x.dtype, device=x.device).reshape(x.shape)

def perplexity_with_my_rmsnorm(model: torch.nn.Module, data: torch.Tensor) -> float:
    norms = [m for m in model.modules() if isinstance(m, minigpt.RMSNorm)]
    for m in norms:
        m.forward = lambda x, m=m: rms_norm_t(x, m.weight, m.eps)   # подменяем слой на вашу функцию
    try:
        with torch.no_grad():
            return minigpt.perplexity(model, data)
    finally:
        for m in norms:
            del m.forward                                            # возвращаем родную реализацию

part = test[:2000]
with torch.no_grad():
    ppl_torch = minigpt.perplexity(modern, part)
ppl_mine = perplexity_with_my_rmsnorm(modern, part)
print(f"perplexity на первых 2000 символах главы: встроенная RMSNorm {ppl_torch:.4f}, ваша {ppl_mine:.4f}")
'''),
("md", """
Числа совпали: на настоящей обученной модели ваша функция делает ту же работу, что и слой из `minigpt.py`. (Python-циклы вместо тензорных операций, поэтому медленнее — для обучения такая подмена не годится, а для проверки идеи вполне.)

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
