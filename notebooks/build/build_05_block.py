"""Builds notebooks/05-transformer-block.ipynb (section 6: the transformer block). Student-facing text is Russian."""
import sys

import nbformat as nbf

FORM_OURS = '''# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_layer_norm(x: Vector, gamma: Vector, beta: Vector, eps: float = 1e-5) -> Vector:
    n = len(x)
    mu = sum(x) / n
    var = sum((v - mu) ** 2 for v in x) / n
    return [g * (v - mu) / math.sqrt(var + eps) + b for v, g, b in zip(x, gamma, beta)]

def _same_vector(x: Vector, y: Vector) -> bool:
    try:
        return len(x) == len(y) and all(abs(a - b) < 1e-9 for a, b in zip(x, y))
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

_choose('layer_norm', _our_layer_norm,
        [([1, 2, 3, 4, 5], [1] * 5, [0] * 5),
         ([7, 7, 7], [2, 2, 2], [0.5, -0.5, 0]),
         ([3, 1], [0.5, 0.5], [10, 20])],
        _same_vector)'''

md = nbf.v4.new_markdown_cell


def code(src, kind=None):
    c = nbf.v4.new_code_cell(src)
    if kind == 'form':
        c.metadata['cellView'] = 'form'
    return c


cells = [
    md("""# Собираем блок трансформера

Ноутбук к разделу 6 курса «LLM без магии».

Соберём блок трансформера из статьи 2017 года по кирпичику: многоголовое внимание, позиционные кодировки, остаточные связи, LayerNorm, полносвязный слой и причинную маску. Ничего обучать не будем — проверим, что каждая деталь делает то, что обещано в уроках, и посчитаем параметры.

Запускайте ячейки по очереди: `Shift+Enter`. Всё работает на процессоре за секунды."""),
    code("""import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_ = torch.manual_seed(0)"""),
    md("""## 1. Многоголовое внимание

Знакомая формула из раздела 5, только $Q$, $K$, $V$ режутся на `n_heads` кусков, каждая голова считает внимание отдельно, а результаты склеиваются и проходят через ещё одну матрицу $W_O$."""),
    code("""class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_head = n_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, causal: bool = False, memory: torch.Tensor | None = None) -> torch.Tensor:
        # memory — чужая последовательность (выход энкодера): тогда K и V берутся из неё
        src = x if memory is None else memory
        B, T, D = x.shape
        S = src.shape[1]
        # (B, длина, D) -> (B, головы, длина, d_head)
        split = lambda t, n: t.view(B, n, self.h, self.d_head).transpose(1, 2)
        q, k, v = split(self.W_q(x), T), split(self.W_k(src), S), split(self.W_v(src), S)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)   # (B, головы, T, T)
        if causal:
            future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(future, float("-inf"))      # будущее получает вес 0 после softmax
        self.weights = F.softmax(scores, dim=-1)                    # сохраняем, чтобы потом посмотреть
        out = self.weights @ v                                      # (B, головы, T, d_head)
        out = out.transpose(1, 2).reshape(B, T, D)                  # склеиваем головы обратно
        return self.W_o(out)

mha = MultiHeadAttention(d_model=16, n_heads=4)
x = torch.randn(1, 5, 16)          # 1 пример, 5 токенов, эмбеддинги длины 16
print("вход:", tuple(x.shape), "выход:", tuple(mha(x).shape), "веса:", tuple(mha.weights.shape))"""),
    md("""Веса внимания имеют размер (1, 4, 5, 5): у каждой из 4 голов своя матрица «кто на кого смотрит» 5×5.

## 2. Внимание не знает порядка

Переставим токены местами. Если модель не знает позиций, выход должен переставиться точно так же, и больше ничего не изменится."""),
    code("""perm = torch.tensor([3, 0, 4, 1, 2])
out = mha(x)
out_perm = mha(x[:, perm])
print("выход для переставленных токенов = переставленный выход:", torch.allclose(out[:, perm], out_perm, atol=1e-6))"""),
    md("""Так и есть: для внимания «Онегин любит Татьяну» и «Татьяну любит Онегин» — один и тот же набор слов. Чтобы порядок что-то значил, к эмбеддингам добавляют позиционные кодировки.

## 3. Синусоидальные позиционные кодировки"""),
    code("""def sinusoidal_pe(T: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(T).unsqueeze(1)                           # (T, 1)
    i = torch.arange(0, d_model, 2)                               # чётные номера
    angle = pos / (10000 ** (i / d_model))                        # (T, d_model/2)
    pe = torch.zeros(T, d_model)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe

pe = sinusoidal_pe(5, 16)
out = mha(x + pe)
out_perm = mha(x[:, perm] + pe)          # позиции те же, токены переставлены
print("с позициями перестановка по-прежнему ничего не меняет?", torch.allclose(out[:, perm], out_perm, atol=1e-6))"""),
    md("""Теперь у одного и того же токена на разных местах разные векторы, и модель видит порядок.

## 4. Блок целиком

В статье 2017 года блок устроен так (нормализация стоит **после** сложения — об этом ещё поговорим в разделе 10):

```
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + FFN(x))
```

Внимание мы уже собрали, а вот LayerNorm соберём сами."""),
    md("""### Ваша функция

LayerNorm — это формула $\\gamma \\cdot \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} + \\beta$ для одного вектора. Ею устроен каждый шаг «нормализуй после сложения» в блоке, и две такие нормализации стоят в каждом блоке стопки. Поэтому функция `layer_norm(x, gamma, beta, eps=1e-5)` — сердце этого пункта: на ней дальше работают все блоки модели.

Напишите её сами — это задача «LayerNorm» ([урок 6.4, шаг 5](https://stepik.org/lesson/2777851/step/5?unit=2819108) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше."""),
    code("""import math   # импорты оставьте
Vector = list[float]   # псевдоним типа оставьте

# ↓↓↓ вставьте сюда свою функцию layer_norm (вместо этой заготовки) ↓↓↓
def layer_norm(x: Vector, gamma: Vector, beta: Vector, eps: float = 1e-5) -> Vector:
    \"\"\"LayerNorm одного вектора x.\"\"\"
    raise NotImplementedError
"""),
    code(FORM_OURS, "form"),
    md("""Ваша функция работает с обычными списками, а блок — с тензорами. Обёртка ниже ровно это и делает: берёт каждый вектор-токен, превращает в список, вызывает `layer_norm` и собирает тензор обратно. Градиенты через неё не идут, но обучения в этом ноутбуке нет, а в обученных моделях раздела 7 будет обычный `nn.LayerNorm`."""),
    code("""class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff)      # расширяем
        self.down = nn.Linear(d_ff, d_model)    # сжимаем обратно

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.relu(self.up(x)))    # применяется к каждому токену отдельно

class LayerNorm(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))    # gamma
        self.bias = nn.Parameter(torch.zeros(d_model))     # beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, b = self.weight.tolist(), self.bias.tolist()
        rows = x.detach().reshape(-1, x.shape[-1]).tolist()          # каждый токен — список чисел
        out = [layer_norm(row, g, b) for row in rows]                # ваша (или наша) функция
        return torch.tensor(out, dtype=x.dtype).reshape(x.shape)

class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        x = self.norm1(x + self.attn(x, causal))   # остаточная связь + нормализация
        x = self.norm2(x + self.ffn(x))
        return x

block = Block(d_model=16, n_heads=4, d_ff=64)
y = block(x + pe)
print("вход и выход блока одного размера:", tuple(x.shape), tuple(y.shape))
print("после вашего LayerNorm у каждого токена среднее ≈ 0 и разброс ≈ 1:")
print("  средние:", y.mean(-1).detach().numpy().round(3))
print("  разбросы:", y.std(-1, unbiased=False).detach().numpy().round(3))"""),
    md("""Выход блока того же размера, что вход, поэтому блоки можно ставить друг за другом сколько угодно раз.

## 5. Причинная маска

Для языковой модели токен не должен видеть будущее. Включим маску и посмотрим на веса первой головы."""),
    code("""_ = block(x + pe, causal=True)
print(block.attn.weights[0, 0].detach().numpy().round(2))"""),
    md("""Выше диагонали — нули: первый токен видит только себя, второй — себя и первого, и так далее.

Проверим, что это действительно так: изменим последний токен и убедимся, что выходы для первых четырёх не поменялись."""),
    code("""x2 = x.clone()
x2[0, 4] = torch.randn(16)                  # другой последний токен
y1 = block(x + pe, causal=True)
y2 = block(x2 + pe, causal=True)
print("первые 4 токена не изменились:", torch.allclose(y1[0, :4], y2[0, :4], atol=1e-6))
print("последний изменился:", not torch.allclose(y1[0, 4], y2[0, 4]))"""),
    md("""Поэтому одна последовательность из $n$ токенов даёт сразу $n$ обучающих примеров: на каждой позиции модель предсказывает следующий токен, не подглядывая в ответ.

## 6. Внимание на энкодер

В переводчике из статьи у декодера есть третья часть — внимание на выход энкодера. Это тот же класс: запросы берутся из декодера, а ключи и значения — из энкодера. Пусть оригинал — 5 токенов, а перевод написан на 3 токена."""),
    code("""enc_out = torch.randn(1, 5, 16)      # выход энкодера: 5 токенов оригинала
dec_x = torch.randn(1, 3, 16)        # декодер: 3 уже написанных токена перевода
cross = MultiHeadAttention(d_model=16, n_heads=4)
y = cross(dec_x, memory=enc_out)
print("выход:", tuple(y.shape), " веса:", tuple(cross.weights.shape))"""),
    md("""Веса — (1, 4, 3, 5): каждый из 3 токенов перевода в каждой из 4 голов распределяет внимание по 5 токенам оригинала. Маска здесь не нужна: оригинал известен целиком. Это ровно внимание Бахданау из урока 5.1, только без рекуррентной сети.

## 7. Вся модель: от номеров токенов к вероятностям

Языковой модели вроде GPT энкодер не нужен: только стопка блоков с маской. Соберём её целиком — таблица эмбеддингов, позиции, несколько блоков и линейный слой, который превращает вектор каждой позиции в оценки для всех токенов словаря."""),
    code("""class TinyLM(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_heads: int, d_ff: int, n_blocks: int, max_len: int = 256) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.register_buffer("pe", sinusoidal_pe(max_len, d_model))
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_ff) for _ in range(n_blocks))
        self.head = nn.Linear(d_model, vocab)     # вектор позиции -> оценка для каждого токена словаря

    def forward(self, idx: torch.Tensor) -> torch.Tensor:                       # idx: (B, T) — номера токенов
        x = self.emb(idx) + self.pe[: idx.shape[1]]
        for b in self.blocks:
            x = b(x, causal=True)
        return self.head(x)                       # (B, T, vocab) — логиты

lm = TinyLM(vocab=84, d_model=32, n_heads=4, d_ff=128, n_blocks=4)
idx = torch.randint(0, 84, (2, 10))               # 2 текста по 10 символов
logits = lm(idx)
probs = F.softmax(logits, dim=-1)
print("логиты:", tuple(logits.shape))
print("сумма вероятностей на позиции 0 первого текста:", round(probs[0, 0].sum().item(), 4))"""),
    md("""Форма логитов — (2, 10, 84): для каждого из 2 текстов, на каждой из 10 позиций — 84 оценки, по одной на символ словаря. Softmax по последней оси превращает их в вероятности следующего символа. Модель не обучена, поэтому вероятности пока почти равные. Обучим такую модель на «Онегине» в разделе 7.

## 8. Сколько параметров в блоке

Возьмём размеры базовой модели из статьи: $d_{model} = 512$, 8 голов, $d_{ff} = 2048$."""),
    code("""def count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

big = Block(d_model=512, n_heads=8, d_ff=2048)
print(f"внимание:   {count(big.attn):>10,}")
print(f"FFN:        {count(big.ffn):>10,}")
print(f"LayerNorm:  {count(big.norm1) + count(big.norm2):>10,}")
print(f"весь блок:  {count(big):>10,}")
print(f"доля FFN:   {count(big.ffn) / count(big):.2f}")"""),
    md("""Две трети параметров блока — в FFN. Внимание решает, **откуда** взять информацию, а FFN — **что** с ней сделать; в нём, как считается, и хранится большая часть «знаний» модели.

## Попробуйте сами

- Поменяйте `n_heads` в `big` на 16. Изменится ли число параметров? Почему?
- Поставьте `d_ff=4096` и посмотрите, как изменится доля FFN.
- В пункте 5 уберите `causal=True` и посмотрите на матрицу весов."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, sys.argv[1])
