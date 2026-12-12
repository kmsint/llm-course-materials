"""Builds notebooks/04-attention.ipynb (section 5: attention). Student-facing text is Russian."""
import sys

import nbformat as nbf

FORM_OURS = '''# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_attention(q: Vector, keys: Matrix, values: Matrix) -> Vector:
    d = len(q)
    scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(d) for k in keys]
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    weights = [e / total for e in exps]
    return [sum(w * v[i] for w, v in zip(weights, values)) for i in range(len(values[0]))]

def _same_vector(x: Vector, y: Vector) -> bool:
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

_choose('attention', _our_attention,
        [([1, 0], [[2, 0], [0, 1], [1, 1]], [[1, 0], [0, 1], [0.5, 0.5]]),
         ([1, 2, 3, 4], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], [[1], [2], [3], [4]]),
         ([100] * 16, [[100] * 16, [99] * 16, [-100] * 16], [[1, 2], [3, 4], [5, 6]])],
        _same_vector)'''

md = nbf.v4.new_markdown_cell


def code(src, kind=None):
    c = nbf.v4.new_code_cell(src)
    if kind == 'form':
        c.metadata['cellView'] = 'form'
    return c


cells = [
    md("""# Внимание своими руками

Ноутбук к разделу 5 курса «LLM без магии».

Здесь нет обучения и нет PyTorch — только NumPy и несколько строк кода. Мы соберём механизм внимания из трёх операций: скалярного произведения, softmax и взвешенной суммы. А потом посмотрим, как из него получается self-attention — сердце трансформера.

Запускайте ячейки по очереди: `Shift+Enter`."""),
    md("## 1. Два кирпичика: скалярное произведение и softmax"),
    code("""import numpy as np
np.set_printoptions(precision=3, suppress=True)

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)   # вычитаем максимум: результат тот же, а экспонента не переполнится
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

a = np.array([1.0, 2.0, 3.0])
b = np.array([1.0, 0.0, -1.0])
print("a · b =", a @ b)                         # 1*1 + 2*0 + 3*(-1)
print("softmax([2, 0, 1]) =", softmax(np.array([2.0, 0.0, 1.0])))"""),
    md("""## 2. Мягкий поиск

Возьмём те же ключи и значения, что в демке урока 5.2. Ключи — точки на плоскости, значения — цвета в RGB."""),
    code("""names = ["кот", "собака", "машина", "поезд", "роза"]
K = np.array([[0.9, 0.3], [0.6, 0.8], [-0.8, 0.5], [-0.7, -0.6], [0.4, -0.9]])   # ключи
V = np.array([[230, 80, 60], [240, 170, 40], [60, 150, 80], [50, 110, 220], [170, 80, 200]])  # значения

def soft_search(q: np.ndarray, K: np.ndarray, V: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    scores = K @ q                  # оценка для каждого ключа: скалярное произведение
    w = softmax(scores * scale)     # веса: неотрицательные, в сумме 1
    return w @ V, w                 # результат: взвешенная сумма значений

q = np.array([0.8, 0.6])
out, w = soft_search(q, K, V, scale=3.0)
for n, wi in zip(names, w):
    print(f"{n:8s} вес {wi:.2f}")
print("результат (цвет):", out.round())"""),
    md("""Попробуйте поменять `q` и `scale`. При большом `scale` почти весь вес уходит одному ключу — получается обычный словарь. При маленьком веса выравниваются, и результат становится средним всех значений.

## 3. Зачем делить на √d

В настоящих моделях векторы не двумерные, а длиной $d$ = 64, 128 и больше. Посмотрим, какими получаются скалярные произведения случайных векторов, у которых каждое число в среднем 0 и разброс 1."""),
    code("""rng = np.random.default_rng(0)
for d in [2, 16, 64, 512]:
    x = rng.standard_normal((10000, d))
    y = rng.standard_normal((10000, d))
    dots = (x * y).sum(axis=1)
    print(f"d = {d:3d}: типичный размер q·k {dots.std():6.2f}  (√d = {np.sqrt(d):5.2f})")"""),
    md("""Типичный размер скалярного произведения растёт как $\\sqrt d$. Что это значит для softmax? Возьмём запрос и 10 случайных ключей, посмотрим на самый большой вес и усредним по 1000 попыток."""),
    code("""for d in [2, 16, 64, 512]:
    raw, scaled = [], []
    for _ in range(1000):
        q = rng.standard_normal(d)
        keys = rng.standard_normal((10, d))
        raw.append(softmax(keys @ q).max())
        scaled.append(softmax(keys @ q / np.sqrt(d)).max())
    print(f"d = {d:3d}: самый большой вес без деления {np.mean(raw):.2f}, с делением на √d {np.mean(scaled):.2f}")"""),
    md("""Без деления при большом $d$ один ключ забирает почти весь вес: softmax «насыщается». Тогда градиент почти нулевой — модель не может научиться перераспределять внимание. Деление на $\\sqrt d$ возвращает оценки к привычному размеру при любом $d$."""),
    md("""### Ваша функция

Мы только что пощупали внимание для одного запроса: оценки, деление на $\\sqrt d$, softmax, взвешенная сумма значений. Соберём всё в одну функцию `attention(q, keys, values)`: она берёт один запрос и возвращает смесь значений. Дальше self-attention в пункте 4 — это та же функция, вызванная по разу для каждого слова.

Напишите её сами — это задача «внимание для одного запроса» ([урок, шаг 2](https://stepik.org/lesson/2777845/step/2?unit=2819102) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше."""),
    code("""import math   # импорты оставьте
Vector = list[float]   # псевдонимы типов оставьте
Matrix = list[list[float]]

# ↓↓↓ вставьте сюда свою функцию attention (вместо этой заготовки) ↓↓↓
def attention(q: Vector, keys: Matrix, values: Matrix) -> Vector:
    \"\"\"Взвешенная сумма values с весами softmax(q·k / sqrt(d)).\"\"\"
    raise NotImplementedError
"""),
    code(FORM_OURS, "form"),
    code("""q2 = np.array([0.8, 0.6])
mine = attention(q2.tolist(), K.tolist(), V.tolist())          # ваша (или наша) функция: обычные списки
ref, _ = soft_search(q2, K, V, scale=1 / np.sqrt(2))            # то же через NumPy из пункта 2, d = 2
print("attention для запроса q из пункта 2, цвет:", np.round(mine))
print("то же через soft_search из пункта 2:      ", ref.round())"""),
    md("""## 4. Self-attention: «он» ищет, к кому относится

В self-attention каждое слово предложения само делает запрос, а ключи и значения — тоже слова того же предложения. Запрос, ключ и значение получаются из эмбеддинга слова умножением на три матрицы: $W_Q$, $W_K$, $W_V$.

В обученной модели эти матрицы находит градиентный спуск. Мы же зададим их руками, чтобы было видно, как это работает. Эмбеддинг каждого слова — пять признаков:"""),
    code("""features = ["сущ. м. р.", "сущ. ж. р.", "глагол", "местоим. м. р.", "местоим. ж. р."]
emb = {
    "онегин":    [1, 0, 0, 0, 0],
    "встретил":  [0, 0, 1, 0, 0],
    "татьяну":   [0, 1, 0, 0, 0],
    "и":         [0, 0, 0, 0, 0],
    "он":        [0, 0, 0, 1, 0],
    "улыбнулся": [0, 0, 1, 0, 0],
}
words = list(emb)
X = np.array([emb[w] for w in words], dtype=float)      # 6 слов × 5 признаков

# W_Q: местоимение мужского рода «спрашивает» про существительное мужского рода (и наоборот для женского)
W_Q = np.zeros((5, 5)); W_Q[3, 0] = 8.0; W_Q[4, 1] = 8.0
W_K = np.eye(5)                     # ключ = сами признаки слова
W_V = np.eye(5)                     # значение = сами признаки слова

Q, Kx, Vx = X @ W_Q, X @ W_K, X @ W_V
d = Q.shape[1]
weights = softmax(Q @ Kx.T / np.sqrt(d))                 # матрица весов: 6 запросов × 6 ключей
print("строка - кто смотрит, столбец - на кого\\n")
print(" " * 11 + "".join(f"{w[:8]:>10s}" for w in words))
for w, row in zip(words, weights):
    print(f"{w:>11s}" + "".join(f"{x:10.2f}" for x in row))"""),
    md("""Строка «он» почти весь вес — около 0,88 — отдаёт «онегин». Остальные слова ничего не спрашивают (их запрос — нулевой вектор), поэтому их веса равномерные: $1/6 \\approx 0{,}17$.

Результат self-attention для каждого слова — смесь значений с этими весами. Посмотрите, что получилось у «он»:"""),
    code("""out = np.array([attention(q.tolist(), Kx.tolist(), Vx.tolist()) for q in Q])   # ваша функция, по запросу на слово
print("то же, что матричная форма weights @ Vx:", np.allclose(out, weights @ Vx))
print("признаки «он» после внимания:")
for f, x in zip(features, out[words.index("он")]):
    print(f"  {f:16s} {x:.2f}")"""),
    md("""В новом представлении «он» несёт признак «существительное мужского рода» — информацию, которую он «подсмотрел» у Онегина.

Но посмотрите и на признак «местоим. м. р.»: он почти пропал. Выход внимания — **только смесь значений**, и раз «он» почти не смотрит на себя, от него самого в смеси почти ничего не осталось. В трансформере эту беду решает **остаточная связь** (урок 6.4): выход внимания не заменяет вектор слова, а прибавляется к нему."""),
    code("""residual = X + out          # вход + то, что подсмотрено
print("признаки «он» после остаточной связи:")
for f, x in zip(features, residual[words.index("он")]):
    print(f"  {f:16s} {x:.2f}")"""),
    md("""Теперь у «он» есть и своё («местоимение»), и подсмотренное («кто такой — Онегин»). Именно так в трансформере слова обогащают друг друга смыслом.

И честная оговорка: признаки вроде «сущ. м. р.» мы придумали сами, чтобы было видно, что происходит. В обученной модели векторы и матрицы находит градиентный спуск, и отдельные числа редко так легко прочитать.

## 5. Всё одной формулой

Мы только что посчитали

$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q K^\\top}{\\sqrt d}\\right) V$$

для всех слов сразу — одним умножением матриц, без цикла по словам. Это и есть главное преимущество перед рекуррентной сетью."""),
    code("""print("X:", X.shape, " Q, K, V:", Q.shape, " веса:", weights.shape, " выход:", out.shape)"""),
    md("""Матрица весов — 6×6: каждое слово с каждым. Для текста из $n$ токенов это $n^2$ чисел — запомните, к этому мы вернёмся в разделе 12.

## Попробуйте сами

- Добавьте в предложение «она» с признаком местоимения женского рода и проверьте, что она смотрит на «татьяну».
- Уменьшите число 8.0 в `W_Q` до 2.0. Что происходит с весом «он» → «онегин»?
- Уберите деление на `np.sqrt(d)` и сравните."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, sys.argv[1])
