import os
import sys
from nbutil import build, execute, outputs

PATH = "../07a-optimizers-and-schedules.ipynb"
cells = [
("md", """
# Оптимизаторы, шаг обучения и кривые лосса

Ноутбук к урокам 8.2–8.4 курса «LLM без магии».

1. Сравним SGD, импульс и Adam на простой «овражной» функции и посмотрим на их траектории.
2. Обучим нейросетевую биграммную модель на «Онегине» разными оптимизаторами и с разным шагом обучения.
3. Нарисуем расписания шага обучения и проверим, как они влияют на результат.

Видеокарта не нужна: всё обучается за пару минут на процессоре.
"""),
("code", """
import math, os, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
"""),
("md", """
## 1. Овраг

Возьмём функцию двух переменных $f(x, y) = \\tfrac{1}{2}x^2 + 50y^2$. Её минимум — в точке $(0, 0)$. Вдоль $y$ функция в 100 раз круче, чем вдоль $x$: это длинный узкий овраг. Похожие овраги встречаются в функциях потерь нейросетей — по одним параметрам лосс меняется резко, по другим еле-еле.

SGD и импульс напишем сами — это по несколько строк. А вот шаг Adam — самую важную из трёх функций — напишете вы: в отдельной ячейке ниже.
"""),
("code", """
def grad(p: np.ndarray) -> np.ndarray:
    x, y = p
    return np.array([x, 100 * y])

def f(p: np.ndarray) -> float:
    x, y = p
    return 0.5 * x**2 + 50 * y**2

def sgd(p: np.ndarray, lr: float = 0.018, steps: int = 60) -> np.ndarray:
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * grad(p)
        path.append(p.copy())
    return np.array(path)

def momentum(p: np.ndarray, lr: float = 0.005, beta: float = 0.9, steps: int = 60) -> np.ndarray:
    v = np.zeros(2)
    path = [p.copy()]
    for _ in range(steps):
        v = beta * v + grad(p)          # «скорость» накапливает прошлые градиенты
        p = p - lr * v
        path.append(p.copy())
    return np.array(path)
"""),
("md", """
### Ваша функция

Адам — это один и тот же шаг, повторённый много раз: берём градиент, обновляем два скользящих средних ($m$ и $v$), делим на поправку смещения и двигаем параметры. Соберём этот шаг в функцию `adam_step(theta, grad, m, v, t, ...)`: она работает со списками чисел и возвращает новые `theta`, `m`, `v`.

Напишите её сами — это задача «один шаг Adam» ([урок 8.2, шаг 4](https://stepik.org/lesson/2777861/step/4?unit=2819118) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на двух примерах и напечатает, чья версия работает дальше: на ней пойдут и «овраг» ниже, и обучение модели в разделе 3.
"""),
("code", """
import math   # импорты оставьте
Vector = list[float]   # псевдоним типа оставьте

# ↓↓↓ вставьте сюда свою функцию adam_step (вместо этой заготовки) ↓↓↓
def adam_step(theta: Vector, grad: Vector, m: Vector, v: Vector, t: int, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> tuple[Vector, Vector, Vector]:
    \"\"\"Один шаг Adam с поправкой на смещение. Вернуть (theta, m, v).\"\"\"
    raise NotImplementedError
"""),
("code", """
# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_adam_step(theta: Vector, grad: Vector, m: Vector, v: Vector, t: int, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> tuple[Vector, Vector, Vector]:
    new_theta, new_m, new_v = [], [], []
    for p, g, m_i, v_i in zip(theta, grad, m, v):
        m_i = beta1 * m_i + (1 - beta1) * g
        v_i = beta2 * v_i + (1 - beta2) * g * g
        m_hat = m_i / (1 - beta1 ** t)
        v_hat = v_i / (1 - beta2 ** t)
        new_theta.append(p - lr * m_hat / (math.sqrt(v_hat) + eps))
        new_m.append(m_i)
        new_v.append(v_i)
    return new_theta, new_m, new_v

def _same_adam(x: tuple[Vector, Vector, Vector], y: tuple[Vector, Vector, Vector]) -> bool:
    try:
        return all(len(a) == len(b) and all(abs(p - q) < 1e-6 for p, q in zip(a, b)) for a, b in zip(x, y)) and len(x) == len(y)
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

_choose('adam_step', _our_adam_step, [
    ([1.0, -2.0], [10.0, 0.1], [0.0, 0.0], [0.0, 0.0], 1),
    ([0.5, 0.5], [0.2, -0.4], [0.05, 0.01], [0.001, 0.0004], 10),
], _same_adam)
"""),
("md", """
Теперь пустим `adam_step` по оврагу: параметры $(x, y)$ — это `theta`, а `m` и `v` переходят от шага к шагу.
"""),
("code", """
def adam(p: np.ndarray, lr: float = 0.5, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8, steps: int = 60) -> np.ndarray:
    theta, m, v = [float(a) for a in p], [0.0, 0.0], [0.0, 0.0]
    path = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(np.array(theta)).tolist()
        theta, m, v = adam_step(theta, g, m, v, t, lr, b1, b2, eps)   # ваша (или наша) функция
        path.append(np.array(theta))
    return np.array(path)

start = np.array([-9.0, 1.0])
paths = {"SGD": sgd(start), "Импульс": momentum(start), "Adam": adam(start)}

xs, ys = np.meshgrid(np.linspace(-10, 2, 200), np.linspace(-1.5, 1.5, 200))
plt.figure(figsize=(9, 4))
plt.contour(xs, ys, 0.5 * xs**2 + 50 * ys**2, levels=20, colors="lightgray")
for name, path in paths.items():
    plt.plot(path[:, 0], path[:, 1], "o-", ms=3, label=name)
plt.legend(); plt.title("60 шагов трёх оптимизаторов"); plt.show()

for name, path in paths.items():
    print(f"{name:8} после 60 шагов: f = {f(path[-1]):.4f}")
"""),
("md", """
Что видно:

- **SGD** быстро скатывается на дно оврага по $y$, а дальше еле ползёт по пологому $x$. Шаг больше сделать нельзя: по крутому направлению $y$ он начнёт улетать (попробуйте `lr=0.021`).
- **Импульс** копит «скорость» из прошлых градиентов. Его заносит на поворотах, зато вдоль оврага, где градиент всё время смотрит в одну сторону, скорость накапливается, и он уходит гораздо дальше.
- **Adam** делит шаг по каждой координате на её «типичный» градиент. Крутое направление получает маленький шаг, пологое — большой, и обе координаты идут к минимуму с похожей скоростью. Его тоже немного раскачивает (в нём есть импульс), но к минимуму он подходит ближе всех.

Цена Adam — память: на каждый параметр он хранит два дополнительных числа, $m$ и $v$. В разделе 9 это превратится в гигабайты.

## 2. Нейросетевая биграммная модель

Вернёмся к «Онегину» и к знакомой по уроку 3.5 нейросетевой биграммной модели: таблица $84 \\times 84$ — это параметры, строка для текущего символа — оценки (logits) следующего, softmax превращает их в вероятности, а функция потерь — кросс-энтропия. Модель крошечная и учится за секунды, поэтому на ней удобно сравнивать оптимизаторы.

Лучшее, чего такая модель может достичь на обучающем тексте, — кросс-энтропия посчитанной биграммной модели. Посчитаем это число, чтобы было с чем сравнивать.
"""),
("code", """
DATA_URL = "https://kmsint.github.io/llm-course-materials/data/onegin.txt"
if not os.path.exists("onegin.txt"):
    urllib.request.urlretrieve(DATA_URL, "onegin.txt")
text = open("onegin.txt", encoding="utf-8").read().lower()
vocab = sorted(set(text))
stoi = {c: i for i, c in enumerate(vocab)}
V = len(vocab)
data = torch.tensor([stoi[c] for c in text])
split = text.index("глава восьмая")
xs_tr, ys_tr = data[: split - 1], data[1:split]   # пары «символ → следующий» из глав 1–7

counts = torch.zeros(V, V)
counts.index_put_((xs_tr, ys_tr), torch.ones(len(xs_tr)), accumulate=True)
probs = counts / counts.sum(1, keepdim=True)
best = -torch.log(probs[xs_tr, ys_tr]).mean().item()
print(f"Кросс-энтропия посчитанной биграммной модели на обучении: {best:.3f}")
"""),
("md", """
**Задание к уроку 8.2.** Запишите это число: до какого значения может опуститься лосс нейросетевой биграммной модели на обучающем тексте. В задании его нужно будет перевести в perplexity, как в уроке 2.4: $e^{\\text{лосс}}$ (в Python — `math.exp`).

Теперь функция обучения. На каждом шаге берём 2048 случайных пар из текста — это **батч**.
"""),
("code", """
def train(opt_name: str, lr: float, steps: int = 300, schedule=None, seed: int = 0) -> tuple[list[float], list[float], float]:
    g = torch.Generator().manual_seed(seed)
    W = torch.zeros(V, V, requires_grad=True)     # 7056 параметров, в начале все вероятности равны
    make = {
        "SGD": lambda: torch.optim.SGD([W], lr=lr),
        "Импульс": lambda: torch.optim.SGD([W], lr=lr, momentum=0.9),
        "Adam": lambda: torch.optim.Adam([W], lr=lr),
    }
    own = opt_name == "Ваш Adam"          # шаг делает adam_step, а не torch.optim
    opt = None if own else make[opt_name]()
    m_own, v_own = [0.0] * W.numel(), [0.0] * W.numel()
    losses, lrs = [], []
    for step in range(steps):
        cur_lr = lr * (schedule(step, steps) if schedule else 1.0)
        if opt:
            for group in opt.param_groups:
                group["lr"] = cur_lr
        ix = torch.randint(len(xs_tr), (2048,), generator=g)
        loss = F.cross_entropy(W[xs_tr[ix]], ys_tr[ix])
        if own:
            W.grad = None
            loss.backward()
            theta, m_own, v_own = adam_step(W.detach().flatten().tolist(), W.grad.flatten().tolist(),
                                            m_own, v_own, step + 1, lr=cur_lr)
            with torch.no_grad():
                W.copy_(torch.tensor(theta).view(V, V))
        else:
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(loss.item())
        lrs.append(cur_lr)
    with torch.no_grad():
        final = F.cross_entropy(W[xs_tr], ys_tr).item()
    return losses, lrs, final

def plot(runs: dict, title: str) -> None:
    plt.figure(figsize=(9, 4))
    for label, (losses, _, final) in runs.items():
        plt.plot(losses, label=f"{label}: итог {final:.3f}")
    plt.axhline(best, color="gray", ls="--", label=f"предел {best:.3f}")
    plt.ylim(2.4, 5); plt.xlabel("шаг"); plt.ylabel("лосс"); plt.title(title); plt.legend(); plt.show()
    for label, (_, _, final) in runs.items():
        print(f"{label:22} лосс на всём обучающем тексте: {final:.3f}")
"""),
("md", """
## 3. Три оптимизатора на одной задаче
"""),
("code", """
runs = {
    "SGD, lr=10": train("SGD", 10.0),
    "Импульс, lr=1": train("Импульс", 1.0),
    "Adam, lr=0.1": train("Adam", 0.1),
    "Ваш Adam, lr=0.1": train("Ваш Adam", 0.1),
}
plot(runs, "Оптимизаторы")
"""),
("md", """
Adam почти сразу подходит к пределу. Кривая «Ваш Adam» лежит поверх кривой Adam из PyTorch: это та же формула, только шаг сделан вашей функцией `adam_step` на списках чисел (ноутбук только переводит между списками и тензорами), поэтому она чуть медленнее. SGD и импульс за 300 шагов не успевают: у редких символов строки таблицы получают мало градиента, и простой спуск двигает их медленно. Adam нормирует шаг для каждого параметра отдельно, и редкие параметры учатся так же быстро, как частые. Это одна из причин, почему языковые модели учат Adam и его родственниками.

## 4. Шаг обучения: мало, в самый раз, слишком много
"""),
("code", """
runs = {
    "Adam, lr=0.01": train("Adam", 0.01),
    "Adam, lr=0.1": train("Adam", 0.1),
    "Adam, lr=10": train("Adam", 10.0),
}
plot(runs, "Один оптимизатор, разный шаг")
"""),
("md", """
- Маленький шаг: лосс падает плавно, но медленно — 300 шагов не хватает.
- Хороший шаг: быстро и почти до предела.
- Слишком большой шаг: лосс скачет и застревает высоко. В больших моделях такой шаг часто кончается расхождением — лосс улетает в бесконечность, и в логах появляется `nan`.

## 5. Расписание шага обучения

Шаг не обязан быть постоянным. Три популярных варианта:

- **постоянный** — как выше;
- **разогрев + косинус**: первые шаги шаг растёт от нуля (модель в начале хрупкая, большие шаги её ломают), потом плавно убывает по косинусу почти до нуля;
- **WSD** (warmup — stable — decay): разогрев, долгая «полка» с постоянным шагом и быстрый спуск в конце.
"""),
("code", """
WARMUP = 0.05

def cosine(step: int, total: int) -> float:
    if step < WARMUP * total:
        return step / (WARMUP * total)
    progress = (step - WARMUP * total) / (total * (1 - WARMUP))
    return 0.5 * (1 + math.cos(math.pi * progress))

def wsd(step: int, total: int, decay: float = 0.2) -> float:
    if step < WARMUP * total:
        return step / (WARMUP * total)
    if step < (1 - decay) * total:
        return 1.0
    return (total - step) / (decay * total)

steps = np.arange(300)
plt.figure(figsize=(9, 3))
plt.plot(steps, [1.0] * 300, label="постоянный")
plt.plot(steps, [cosine(s, 300) for s in steps], label="разогрев + косинус")
plt.plot(steps, [wsd(s, 300) for s in steps], label="WSD")
plt.xlabel("шаг"); plt.ylabel("доля от максимального шага"); plt.legend(); plt.show()
"""),
("code", """
runs = {
    "постоянный": train("Adam", 1.0),
    "разогрев + косинус": train("Adam", 1.0, schedule=cosine),
    "WSD": train("Adam", 1.0, schedule=wsd),
}
plot(runs, "Adam, максимальный шаг 1.0, разные расписания")
"""),
("md", """
С постоянным большим шагом модель быстро находит область минимума, но дальше «дрожит» вокруг него: каждый батч немного другой, и большой шаг каждый раз перебрасывает параметры. Когда шаг в конце уменьшается, дрожь затухает, и лосс опускается ниже. У WSD лосс почти до конца идёт вровень с постоянным шагом и опускается только на последнем участке, когда шаг спускается к нулю.

## 6. Попробуйте сами

- Убедитесь, что SGD в разделе 1 улетает при `lr=0.021`. Почему граница именно $0{,}02$? Подсказка: вдоль $y$ производная равна $100y$, и шаг меняет $y$ в $(1 - 100 \\cdot lr)$ раз.
- Поменяйте долю разогрева `WARMUP` и долю спуска `decay` в WSD.
- Попросите ИИ-ассистента объяснить, зачем в Adam делят на $1 - \\beta^t$ (поправка смещения).
"""),
]
build(PATH, cells)
if "--run" in sys.argv:
    nb = execute(PATH, cwd=os.environ.get("NB_RUN_DIR", "."))   # where onegin.txt is cached
    for i, t in outputs(nb):
        print(f"[{i}]", t[:1500])
