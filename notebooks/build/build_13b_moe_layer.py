"""Builds notebooks/13b-moe-layer.ipynb (section 14: an MoE layer by hand, collapse and balancing).

Student-facing text is Russian. Usage: python build_13b_moe_layer.py notebooks/13b-moe-layer.ipynb
"""
import sys

from nbutil import build

cells = [
    ("md", """# Слой MoE своими руками

Ноутбук к разделу 14 курса «LLM без магии».

1. Соберём слой Mixture of Experts на NumPy: роутер, выбор top-k, смешивание ответов экспертов.
2. Обучим маленькую модель с экспертами на игрушечной задаче и увидим схлопывание своими глазами.
3. Сравним три режима: без балансировки, со вспомогательным лоссом и со смещением без лосса.

Запускайте ячейки по очереди: `Shift+Enter`. Всё работает на обычном процессоре; часть 2 идёт пару минут."""),
    ("md", """## 1. Слой MoE на NumPy

Эксперт — это маленькая полносвязная сеть (раздел 3). Роутер — одна матрица $W_g$: оценка каждому эксперту. Дальше выбираем $k$ лучших и смешиваем их ответы с весами softmax по выбранным оценкам — как в Mixtral."""),
("code", """
import numpy as np
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)

d, n_experts, k = 8, 4, 2          # размер вектора токена, число экспертов, сколько берём

# Каждый эксперт: два слоя с ReLU между ними
experts = [(rng.normal(size=(d, 16)) / d**0.5, rng.normal(size=(16, d)) / 4) for _ in range(n_experts)]
W_g = rng.normal(size=(d, n_experts)) / d**0.5   # роутер

def expert_forward(e: int, x: np.ndarray) -> np.ndarray:
    W1, W2 = experts[e]
    return np.maximum(x @ W1, 0) @ W2
"""),
("md", """
### Ваша функция

Роутер — главное в слое MoE: он решает, каким экспертам достанется токен и с какими весами. Это функция `route(logits, k)`: получает оценки роутера (по одной на эксперта) и возвращает веса **всех** экспертов — у выбранных $k$ это softmax по их оценкам, у остальных ровно ноль.

Напишите её сами — это задача «роутер top-k» ([урок 14.2, шаг 5](https://stepik.org/lesson/2777903/step/5?unit=2819159) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
("code", """
import math   # импорты оставьте
Vector = list[float]   # псевдоним типа оставьте

# ↓↓↓ вставьте сюда свою функцию route (вместо этой заготовки) ↓↓↓
def route(logits: Vector, k: int) -> Vector:
    \"\"\"Веса экспертов: softmax по top-k оценкам, остальным 0.\"\"\"
    raise NotImplementedError
"""),
("code", """
# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_route(logits: Vector, k: int) -> Vector:
    chosen = sorted(range(len(logits)), key=lambda i: -logits[i])[:k]
    m = max(logits[i] for i in chosen)
    exps = {i: math.exp(logits[i] - m) for i in chosen}
    total = sum(exps.values())
    return [exps[i] / total if i in exps else 0.0 for i in range(len(logits))]

def _same_weights(x: Vector, y: Vector) -> bool:
    try:
        return len(x) == len(y) and all(abs(a - b) < 1e-6 for a, b in zip(x, y))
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

_choose('route', _our_route, [([2.0, 1.0, 0.5, -1.0], 2), ([0.3, -0.1, 2.2, 1.9, 0.0, 2.2], 2), ([1000.0, 999.0, 0.0], 2)], _same_weights)
"""),
("code", """
def moe_forward(x: np.ndarray, verbose: bool = False) -> tuple[np.ndarray, list[int]]:
    logits = x @ W_g                          # одна оценка на эксперта
    weights = route(logits.tolist(), k)       # веса всех экспертов; у невыбранных ровно 0
    top = sorted((e for e in range(n_experts) if weights[e] > 0), key=lambda e: -weights[e])   # выбранные
    out = sum(weights[e] * expert_forward(e, x) for e in top)
    if verbose:
        print("оценки роутера:", logits)
        print("выбраны эксперты:", top, "с весами", np.array([weights[e] for e in top]))
    return out, top

x = rng.normal(size=d)                        # один «токен»
out, top = moe_forward(x, verbose=True)
print("выход слоя:", out)
"""),
    ("md", """Остальные эксперты для этого токена не считались вовсе — в этом вся экономия.

Теперь пропустим через слой тысячу случайных токенов и посчитаем **нагрузку**: какая доля выборов досталась каждому эксперту. Идеал — поровну, по $1/4$."""),
    ("code", """X = rng.normal(size=(1000, d))
counts = np.zeros(n_experts)
for x in X:
    _, top = moe_forward(x)
    counts[top] += 1
load = counts / counts.sum()
print("нагрузка:", load)
print("MaxVio (насколько самый загруженный превышает среднюю нагрузку):", round(load.max() / load.mean() - 1, 2))"""),
    ("md", """Пока роутер случайный и ничему не учился, нагрузка почти ровная. Посмотрим, что с ней станет при обучении.

## 2. Обучаем MoE и смотрим на схлопывание

Для обучения возьмём PyTorch: он сам посчитает градиенты (раздел 3). Слой тот же, что выше, только эксперты обучаются.

**Задача.** Точки собраны в 8 облаков, и в каждом облаке своё правило, как из входа получить ответ. Экспертов тоже 8, и на каждый токен работает **один** ($k = 1$, как в Switch Transformer). В идеале каждый эксперт берёт себе одно облако, и нагрузка у всех по $1/8 = 12{,}5\\%$.

Вес выбранного эксперта — его вероятность по softmax среди всех восьми. Так роутер получает градиент: если с этим экспертом ошибка меньше, его вероятность для таких токенов растёт."""),
    ("code", """import torch, torch.nn as nn
torch.set_num_threads(2)

D, E, K, CLOUDS = 16, 8, 1, 8

def make_data(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    centers = torch.randn(CLOUDS, D, generator=g)
    rules = torch.randn(CLOUDS, D, D, generator=g) / D**0.5
    c = torch.randint(0, CLOUDS, (n,), generator=g)
    x = centers[c] + 0.3 * torch.randn(n, D, generator=g)
    y = torch.einsum("nij,nj->ni", rules[c], x)
    return x, y

X, Y = make_data(24000, torch.Generator().manual_seed(1))
x_train, y_train, x_test, y_test = X[:20000], Y[:20000], X[20000:], Y[20000:]

class MoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router = nn.Linear(D, E, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, D)) for _ in range(E)])
        self.bias = torch.zeros(E)      # смещение для балансировки без лосса; градиентом не учится

    def forward(self, x: torch.Tensor, use_bias: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = torch.softmax(self.router(x), dim=-1)            # вероятность каждого эксперта
        choice = p + (self.bias if use_bias else 0)          # смещение влияет только на выбор
        idx = choice.topk(K, dim=-1).indices                 # номера выбранных экспертов
        w = p.gather(-1, idx)                                # веса — без смещения
        out = torch.zeros_like(x)
        for e in range(E):
            mask = (idx == e)
            rows = mask.any(-1)
            if rows.any():
                out[rows] += (w * mask).sum(-1)[rows].unsqueeze(-1) * self.experts[e](x[rows])
        load = torch.stack([(idx == e).any(-1).float().mean() for e in range(E)]) / K
        return out, load, p.mean(0)

def train(mode: str, seed: int, steps: int = 1500, alpha: float = 0.01, rate: float = 0.001) -> tuple[float, torch.Tensor]:
    \"\"\"mode: 'нет' — без балансировки, 'лосс' — вспомогательный лосс, 'смещение' — без лосса.\"\"\"
    torch.manual_seed(seed)
    model = MoE()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(steps):
        i = torch.randint(0, len(x_train), (256,))
        out, load, P = model(x_train[i], use_bias=(mode == "смещение"))
        loss = ((out - y_train[i]) ** 2).mean()
        if mode == "лосс":
            loss = loss + alpha * E * (load * P).sum()       # вспомогательный лосс из Switch Transformer
        opt.zero_grad(); loss.backward(); opt.step()
        if mode == "смещение":
            with torch.no_grad():                            # правило: перегружен — смещение вниз, недогружен — вверх
                model.bias += rate * torch.sign(load.mean() - load)
    with torch.no_grad():
        out, load, _ = model(x_test, use_bias=(mode == "смещение"))
    return ((out - y_test) ** 2).mean().item(), load

mse, load = train("нет", seed=1)
print("нагрузка, %:", (load * 100).round().int().tolist())
print("ошибка на проверке:", round(mse, 4))"""),
    ("md", """Посмотрите на нагрузку: часть экспертов получила **ноль** токенов, а кто-то тянет два облака сразу. Богатые разбогатели: эксперт, которому в начале чуть чаще доставались токены, обучился быстрее, и роутер стал отправлять к нему ещё больше.

## 3. Три режима на пяти запусках

Повторим обучение с пятью разными начальными случайными числами (`seed`) в каждом из трёх режимов. Это займёт пару минут."""),
    ("code", """rows = []
for mode in ["нет", "лосс", "смещение"]:
    for seed in range(5):
        mse, load = train(mode, seed)
        idle = int((load < 0.01).sum())
        maxvio = load.max().item() / load.mean().item() - 1
        rows.append((mode, seed, mse, idle, maxvio))
        print(f"{mode:9s} seed={seed}  ошибка={mse:.4f}  простаивают={idle}  MaxVio={maxvio:.2f}  нагрузка,%={(load*100).round().int().tolist()}")

print()
for mode in ["нет", "лосс", "смещение"]:
    r = [x for x in rows if x[0] == mode]
    print(f"{mode:9s} в среднем: ошибка={sum(x[2] for x in r)/5:.4f}, простаивающих экспертов={sum(x[3] for x in r)/5:.1f}")"""),
    ("md", """Что должно получиться:

- **без балансировки** в каждом запуске простаивает один-три эксперта;
- **вспомогательный лосс** с $\\alpha = 0{,}01$ помогает не всегда: штраф тянет роутер в одну сторону, основная ошибка — в другую, и подобрать силу штрафа непросто;
- **смещение** выравнивает нагрузку во всех запусках, и ошибка у него самая низкая: все восемь экспертов работают.

Это игрушечная задача, и в больших моделях числа другие. Но механизм тот же, что в статье о балансировке без лосса из урока 14.3.

## 4. Попробуйте сами

- Поставьте `alpha=0.1` в режиме «лосс». Выровняется ли нагрузка? Что станет с ошибкой?
- Поменяйте `K = 2` в начале части 2 и перезапустите ячейки. Схлопывание станет сильнее или слабее?
- Сделайте `rate` в десять раз больше или меньше. Что происходит со смещением, если шаг слишком грубый?

Если какая-то строчка непонятна, попросите ИИ-ассистента её объяснить."""),
]

if __name__ == "__main__":
    build(sys.argv[1], cells)
