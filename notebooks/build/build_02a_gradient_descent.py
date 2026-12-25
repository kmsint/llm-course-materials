"""Builds notebooks/02a-gradient-descent.ipynb (lesson 3.2: gradient descent). Student-facing text is Russian.

The three «Ваша функция» slots match the Stepik code tasks of lesson 3.2 (steps 3, 5 and 10):
same names, arguments and annotations, so the student pastes the accepted solution verbatim.
"""
import sys

import nbformat as nbf

LESSON = "https://stepik.org/lesson/2777833/step/{}?unit=2819090"

# Shared by the three form cells: copied verbatim between notebooks (see 01b-ngrams).
CHOOSE = '''def _short(x: object, limit: int = 200) -> str:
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
    globals()[name] = ours'''

# Test functions for the checks. A named wrapper so a failed check prints «derivative(parabola, 5.0)»
# instead of «<function <lambda> at 0x7f…>».
NAMED = '''class _Fn:
    def __init__(self, name: str, fn) -> None:
        self.name, self.fn = name, fn
    def __call__(self, *args):
        return self.fn(*args)
    def __repr__(self) -> str:
        return self.name

# Сравнение с допуском: ваша производная может считать сдвиг чуть иначе (например, в обе стороны)
def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-3 * (1 + abs(b))

def _same_number(x: float, y: float) -> bool:
    try:
        return _close(float(x), y)
    except Exception:
        return False

def _same_vector(x: list, y: list) -> bool:
    try:
        return len(x) == len(y) and all(_close(float(a), b) for a, b in zip(x, y))
    except Exception:
        return False'''

OUR_DERIVATIVE = f'''# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_derivative(f, w: float, h: float = 1e-4) -> float:
    return (f(w + h) - f(w)) / h

{NAMED}

{CHOOSE}

_choose('derivative', _our_derivative,
        [(_Fn("parabola", lambda w: (w - 3) ** 2), 5.0),
         (_Fn("parabola", lambda w: (w - 3) ** 2), 1.0),
         (_Fn("cube", lambda w: w ** 3 - 6 * w), 1.0)],
        _same_number)'''

OUR_GRADIENT = f'''# @title Наш вариант (раскройте, если не хотите писать сами)
Vector = list[float]

def _our_gradient(f, ws: Vector, h: float = 1e-4) -> Vector:
    base = f(ws)
    grads = []
    for i in range(len(ws)):
        moved = ws.copy()   # сдвигаем копию: остальные параметры и сам ws остаются на месте
        moved[i] += h
        grads.append((f(moved) - base) / h)
    return grads

{NAMED}

{CHOOSE}

_choose('gradient', _our_gradient,
        [(_Fn("bowl", lambda ws: (ws[0] - 3) ** 2 + 2 * (ws[1] - 1) ** 2), [5.5, 3.0]),
         (_Fn("mix", lambda ws: ws[0] * ws[1] + ws[2] ** 2), [1.0, 2.0, 3.0]),
         (_Fn("one", lambda ws: (ws[0] - 3) ** 2), [5.0])],
        _same_vector)'''

OUR_DESCENT = f'''# @title Наш вариант (раскройте, если не хотите писать сами)
Vector = list[float]

def _our_descent(f, ws: Vector, lr: float, steps: int) -> Vector:
    ws = ws.copy()
    for _ in range(steps):
        grads = gradient(f, ws)   # ваша gradient, если она прошла проверку
        ws = [w - lr * g for w, g in zip(ws, grads)]
    return ws

{NAMED}

{CHOOSE}

_choose('descent', _our_descent,
        [(_Fn("bowl", lambda ws: (ws[0] - 3) ** 2 + 2 * (ws[1] - 1) ** 2), [5.5, 3.0], 0.1, 1),
         (_Fn("bowl", lambda ws: (ws[0] - 3) ** 2 + 2 * (ws[1] - 1) ** 2), [5.5, 3.0], 0.1, 20),
         (_Fn("one", lambda ws: (ws[0] - 3) ** 2), [7.0], 0.25, 2)],
        _same_vector)'''


def your_function(name, what, step):
    return md(f"""### Ваша функция

{what}

Напишите её сами — это задача урока ([шаг {step}]({LESSON.format(step)}) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.""")


md = nbf.v4.new_markdown_cell


def code(src, kind=None):
    c = nbf.v4.new_code_cell(src)
    if kind == 'form':
        c.metadata['cellView'] = 'form'
    return c


cells = [
    md("""# Градиентный спуск своими руками

Ноутбук к уроку 3.2 курса «LLM без магии».

В уроке вы написали три функции: `derivative` находит наклон сдвигом параметра, `gradient` делает то же для многих параметров, а `descent` спускается по склону. Здесь они заработают на картинках: касательные, стрелки на карте рельефа, пути шарика к дну.

Запускайте ячейки по очереди: `Shift+Enter`. Ничего устанавливать не нужно."""),

    # ---------------------------------------------------------------- 1. derivative
    md("## 1. Наклон: производная сдвигом"),
    your_function("derivative",
                  "Первая функция — `derivative(f, w, h)`: сдвигает параметр `w` на `h` и делит изменение `f` на `h`. Так получается наклон графика в точке `w`.",
                  4),
    code('''import math   # импорты оставьте

# ↓↓↓ вставьте сюда свою функцию derivative (вместо этой заготовки) ↓↓↓
def derivative(f, w: float, h: float = 1e-4) -> float:
    """Наклон функции f в точке w: сдвигаем w на h и делим изменение f на h."""
    raise NotImplementedError'''),
    code(OUR_DERIVATIVE, 'form'),
    md("""Проверим на параболе из урока: в точках 1, 3 и 5 наклон должен выйти около −4, 0 и 4."""),
    code('''def parabola(w: float) -> float:
    return (w - 3) ** 2

for w in [1.0, 3.0, 5.0]:
    print(f"w = {w}:  наклон {derivative(parabola, w):+.4f}")'''),
    md("""Теперь нарисуем. Для нескольких точек проведём касательную с наклоном из `derivative`, а зелёной стрелкой покажем, куда сдвигать параметр, чтобы потери уменьшились: против знака наклона, и тем длиннее, чем круче склон.

Справа — функция с ямками. Формулу её производной мы нигде не писали, но `derivative` это не мешает: она просто вызывает функцию в двух точках."""),
    code('''import matplotlib.pyplot as plt

def bumpy(w: float) -> float:
    return 0.3 * (w - 3) ** 2 + 1.5 * math.sin(2 * w) + 2

def draw_tangents(ax, f, left: float, right: float, points: list[float], title: str) -> None:
    ws = [left + (right - left) * i / 400 for i in range(401)]
    ax.plot(ws, [f(w) for w in ws], color="black", lw=2)
    for w0 in points:
        s = derivative(f, w0)
        dx = 0.8 / max(1, abs(s) / 2)   # на крутом склоне касательная короче, чтобы не уходила за график
        ax.plot([w0 - dx, w0 + dx], [f(w0) - dx * s, f(w0) + dx * s], "--", color="tab:blue")
        ax.plot(w0, f(w0), "o", color="tab:red")
        if abs(s) > 1e-3:   # на дне стрелки нет: двигаться некуда
            ax.annotate("", xy=(w0 - 0.15 * s, f(w0)), xytext=(w0, f(w0)),
                        arrowprops=dict(arrowstyle="->", color="tab:green", lw=2))
        ax.text(w0, f(w0) + 0.5, f"{s:+.1f}", ha="center", va="bottom", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_title(title)
    ax.set_xlabel("параметр w")
    ax.set_ylabel("потери f(w)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
draw_tangents(axes[0], parabola, -1, 7, [0.5, 1.5, 3.0, 4.5, 5.5], "Парабола")
draw_tangents(axes[1], bumpy, -1, 7, [0.0, 1.0, 2.2, 3.8, 5.0, 6.2], "Функция с ямками")
plt.tight_layout()
plt.show()'''),
    md("""Числа над точками — наклоны. Где наклон положительный, стрелка смотрит влево, где отрицательный — вправо, и всегда под гору. У функции с ямками стрелки иногда ведут в разные ямки: производная знает только склон под ногами, а не где самое глубокое место."""),

    # ---------------------------------------------------------------- 2. gradient
    md("## 2. Градиент: наклон по каждому параметру"),
    your_function("gradient",
                  "Вторая функция — `gradient(f, ws, h)`: сдвигает по одному параметру, остальные держит на месте, и возвращает список частных производных. Функция потерь `f` здесь получает список параметров.",
                  6),
    code('''import math   # импорты оставьте

Vector = list[float]

# ↓↓↓ вставьте сюда свою функцию gradient (вместо этой заготовки) ↓↓↓
def gradient(f, ws: Vector, h: float = 1e-4) -> Vector:
    """Частные производные f в точке ws: сдвигаем по одному параметру, остальные на месте."""
    raise NotImplementedError'''),
    code(OUR_GRADIENT, 'form'),
    md("""Чаша из урока, $f(w_1, w_2) = (w_1 - 3)^2 + 2(w_2 - 1)^2$. В белой точке $(5{,}5;\\ 3)$ градиент должен выйти около $(5;\\ 8)$."""),
    code('''def bowl(ws: Vector) -> float:
    return (ws[0] - 3) ** 2 + 2 * (ws[1] - 1) ** 2

print("градиент в (5.5, 3):", [round(g, 4) for g in gradient(bowl, [5.5, 3.0])])
print("градиент на дне (3, 1):", [round(g, 4) for g in gradient(bowl, [3.0, 1.0])])'''),
    md("""Разложим стрелки по карте рельефа. В каждой точке сетки посчитаем градиент и нарисуем стрелку **против** него — туда, куда шагнёт спуск."""),
    code('''def draw_map(ax, f, left: float, right: float, bottom: float, top: float, levels: int = 15) -> None:
    n = 120
    xs = [left + (right - left) * i / n for i in range(n + 1)]
    ys = [bottom + (top - bottom) * j / n for j in range(n + 1)]
    zs = [[f([x, y]) for x in xs] for y in ys]
    ax.contour(xs, ys, zs, levels=levels, colors="lightgray", linewidths=1)
    ax.set_xlabel("параметр w₁")
    ax.set_ylabel("параметр w₂")
    ax.set_aspect("equal")

fig, ax = plt.subplots(figsize=(6, 5))
draw_map(ax, bowl, -0.5, 6.5, -2.5, 4.5)
for x in [0, 1, 2, 3, 4, 5, 6]:
    for y in [-2, -1, 0, 1, 2, 3, 4]:
        g = gradient(bowl, [x, y])
        if abs(g[0]) + abs(g[1]) < 1e-2:   # на дне стрелки нет
            continue
        ax.annotate("", xy=(x - 0.06 * g[0], y - 0.06 * g[1]), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color="tab:green", lw=1.5))
ax.plot(3, 1, "*", color="tab:red", markersize=14)
ax.set_title("Стрелки против градиента")
plt.show()'''),
    md("""Стрелки всегда смотрят под гору и пересекают линии равных потерь поперёк: это самый короткий путь вниз из каждой точки. Чем круче склон, тем стрелка длиннее, а у дна (звёздочка) они пропадают. По вертикали чаша круче, чем по горизонтали, поэтому вертикальные составляющие стрелок длиннее.

### Сколько это стоит

Посчитаем, сколько раз `gradient` вызывает функцию потерь. Обернём её в счётчик и попробуем разное число параметров."""),
    code('''calls = 0

def squares(ws: Vector) -> float:
    global calls
    calls += 1
    return sum(w * w for w in ws)

for n in [2, 10, 100, 1000]:
    calls = 0
    gradient(squares, [1.0] * n)
    print(f"параметров {n:>5}: функция потерь вызвана {calls} раз")'''),
    md("""Если ваша функция считает потери один раз без сдвига и по разу на каждый параметр, вызовов на один больше, чем параметров. Для нашей чаши это пустяк. Но настоящие потери — это прогон модели по всему обучающему тексту, и у модели из урока 3.5 параметров около 18 тысяч. Значит, около 18 тысяч прогонов на **каждый** шаг спуска, а шагов нужны тысячи. Как получить все производные за один прогон, разберём в уроке 3.4."""),

    # ---------------------------------------------------------------- 3. descent
    md("## 3. Спуск"),
    your_function("descent",
                  "Третья функция — `descent(f, ws, lr, steps)`: делает `steps` шагов градиентного спуска с шагом обучения `lr` и возвращает итоговые значения параметров. Градиент она берёт у `gradient` из раздела 2 — вашей, если та прошла проверку.",
                  11),
    code('''Vector = list[float]

# ↓↓↓ вставьте сюда свою функцию descent (вместо этой заготовки) ↓↓↓
def descent(f, ws: Vector, lr: float, steps: int) -> Vector:
    """Делает steps шагов градиентного спуска из точки ws и возвращает итоговые параметры."""
    raise NotImplementedError'''),
    code(OUR_DESCENT, 'form'),
    code('''print("1 шаг из (5.5, 3):  ", [round(w, 4) for w in descent(bowl, [5.5, 3.0], 0.1, 1)])
print("30 шагов из (5.5, 3):", [round(w, 4) for w in descent(bowl, [5.5, 3.0], 0.1, 30)])'''),
    md("""Чтобы нарисовать путь шарика, будем делать по одному шагу и запоминать каждую точку. Запустим спуск из одной и той же точки с четырьмя шагами обучения."""),
    code('''def path(f, start: Vector, lr: float, steps: int) -> list[Vector]:
    points = [start]
    for _ in range(steps):
        points.append(descent(f, points[-1], lr, 1))
    return points

start = [0.0, 3.5]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, lr in zip(axes, [0.02, 0.1, 0.45, 0.52]):
    pts = path(bowl, start, lr, 25)
    draw_map(ax, bowl, -0.5, 6.5, -2.5, 4.5)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="tab:blue", markersize=3)
    ax.plot(3, 1, "*", color="tab:red", markersize=14)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-2.5, 4.5)
    ax.set_title(f"шаг обучения {lr}: потери {bowl(pts[-1]):.3g}")
plt.tight_layout()
plt.show()'''),
    md("""Слева направо:

- **0,02** — шарик ползёт: за 25 шагов он так и не добрался до дна.
- **0,1** — уверенный спуск.
- **0,45** — по крутому направлению $w_2$ шарик перепрыгивает дно и мечется вверх-вниз, но всё же сходится.
- **0,52** — каждый прыжок по $w_2$ больше предыдущего, и шарик улетает за край карты: расхождение, как в демке урока.

Обратите внимание: улетает шарик именно по крутому направлению. По пологому $w_1$ шаг 0,52 ещё безопасен, а по крутому $w_2$ уже слишком велик. Один шаг обучения на все параметры приходится подбирать под самое крутое направление.

Посмотрим, как падают потери с каждым шагом."""),
    code('''fig, ax = plt.subplots(figsize=(7, 4))
for lr in [0.02, 0.1, 0.45, 0.52]:
    pts = path(bowl, start, lr, 25)
    ax.plot([bowl(p) for p in pts], "o-", markersize=3, label=f"шаг обучения {lr}")
ax.set_yscale("log")
ax.set_xlabel("шаг спуска")
ax.set_ylabel("потери (логарифмическая шкала)")
ax.legend()
plt.show()'''),

    # ---------------------------------------------------------------- 4. pits
    md("""## 4. Рельеф с двумя ямками

У настоящих потерь рельеф не чаша. Возьмём рельеф с двумя ямками: левая глубже правой. Запустим спуск из нескольких точек."""),
    code('''def two_pits(ws: Vector) -> float:
    return 0.25 * (ws[0] ** 2 - 4) ** 2 + 0.8 * ws[0] + (ws[1] - 1) ** 2 + 2

fig, ax = plt.subplots(figsize=(7, 5))
draw_map(ax, two_pits, -3.5, 3.5, -2, 4, levels=25)
for start in [[3.0, 3.5], [0.5, -1.5], [-0.5, 3.5], [-3.0, -1.0]]:
    pts = path(two_pits, start, 0.05, 80)
    end = pts[-1]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", markersize=2)
    print(f"старт {start} → параметры ({end[0]:.2f}, {end[1]:.2f}), потери {two_pits(end):.2f}")
ax.set_title("Спуск из четырёх точек")
plt.show()'''),
    md("""Шарики, стартовавшие справа, остановились в правой ямке, хотя слева есть ямка глубже. В правой ямке наклон нулевой во все стороны, и градиентный спуск не знает, что где-то есть место получше. Это **локальный минимум**, его вы уже видели в демке урока.

## 5. Попробуйте сами

- Поменяйте `h` в `derivative(parabola, 5.0, h)`: возьмите `1`, `0.1`, `1e-6` и `1e-15`. При большом `h` ответ грубый, при крошечном компьютер начинает путаться в последних знаках дробей. Попросите ИИ-ассистента объяснить, почему.
- Найдите в разделе 3 самый большой шаг обучения, при котором шарик ещё сходится. Подсказка: он связан с крутизной чаши по $w_2$.
- В разделе 4 подберите шаг обучения, при котором шарик из точки `[3.0, 3.5]` перепрыгнет в левую, глубокую ямку.

## Что дальше

Ваша `gradient` честно сдвигает каждый параметр и пересчитывает потери. Для двух параметров это три вызова, для модели с тысячами параметров — тысячи прогонов на каждый шаг. В уроке 3.4 вы узнаете, как получить все производные за один проход назад по вычислению — обратное распространение ошибки. А проверять его будем вот этим самым сдвигом на `h`."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": []}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
