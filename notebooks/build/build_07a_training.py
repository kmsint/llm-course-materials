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

Напишем три оптимизатора сами — это по несколько строк.
"""),
("code", """
def grad(p):
    x, y = p
    return np.array([x, 100 * y])

def f(p):
    x, y = p
    return 0.5 * x**2 + 50 * y**2

def sgd(p, lr=0.018, steps=60):
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * grad(p)
        path.append(p.copy())
    return np.array(path)

def momentum(p, lr=0.005, beta=0.9, steps=60):
    v = np.zeros(2)
    path = [p.copy()]
    for _ in range(steps):
        v = beta * v + grad(p)          # «скорость» накапливает прошлые градиенты
        p = p - lr * v
        path.append(p.copy())
    return np.array(path)

def adam(p, lr=0.5, b1=0.9, b2=0.999, eps=1e-8, steps=60):
    m, v = np.zeros(2), np.zeros(2)
    path = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(p)
        m = b1 * m + (1 - b1) * g        # первый момент: усреднённый градиент
        v = b2 * v + (1 - b2) * g**2     # второй момент: усреднённый квадрат градиента
        m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)   # шаг делится на «типичный размер» градиента
        path.append(p.copy())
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
def train(opt_name, lr, steps=300, schedule=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.zeros(V, V, requires_grad=True)     # 7056 параметров, в начале все вероятности равны
    make = {
        "SGD": lambda: torch.optim.SGD([W], lr=lr),
        "Импульс": lambda: torch.optim.SGD([W], lr=lr, momentum=0.9),
        "Adam": lambda: torch.optim.Adam([W], lr=lr),
    }
    opt = make[opt_name]()
    losses, lrs = [], []
    for step in range(steps):
        cur_lr = lr * (schedule(step, steps) if schedule else 1.0)
        for group in opt.param_groups:
            group["lr"] = cur_lr
        ix = torch.randint(len(xs_tr), (2048,), generator=g)
        loss = F.cross_entropy(W[xs_tr[ix]], ys_tr[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        lrs.append(cur_lr)
    with torch.no_grad():
        final = F.cross_entropy(W[xs_tr], ys_tr).item()
    return losses, lrs, final

def plot(runs, title):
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
}
plot(runs, "Оптимизаторы")
"""),
("md", """
Adam почти сразу подходит к пределу. SGD и импульс за 300 шагов не успевают: у редких символов строки таблицы получают мало градиента, и простой спуск двигает их медленно. Adam нормирует шаг для каждого параметра отдельно, и редкие параметры учатся так же быстро, как частые. Это одна из причин, почему языковые модели учат Adam и его родственниками.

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

def cosine(step, total):
    if step < WARMUP * total:
        return step / (WARMUP * total)
    progress = (step - WARMUP * total) / (total * (1 - WARMUP))
    return 0.5 * (1 + math.cos(math.pi * progress))

def wsd(step, total, decay=0.2):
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
