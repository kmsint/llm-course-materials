"""Builds notebooks/05-transformer-block.ipynb (section 5: the transformer block). Student-facing text is Russian."""
import sys

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Собираем блок трансформера

Ноутбук к разделу 5 курса «LLM без магии».

Соберём блок трансформера из статьи 2017 года по кирпичику: многоголовое внимание, позиционные кодировки, остаточные связи, LayerNorm, полносвязный слой и причинную маску. Ничего обучать не будем — проверим, что каждая деталь делает то, что обещано в уроках, и посчитаем параметры.

Запускайте ячейки по очереди: `Shift+Enter`. Всё работает на процессоре за секунды."""),
    code("""import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_ = torch.manual_seed(0)"""),
    md("""## 1. Многоголовое внимание

Знакомая формула из раздела 4, только $Q$, $K$, $V$ режутся на `n_heads` кусков, каждая голова считает внимание отдельно, а результаты склеиваются и проходят через ещё одну матрицу $W_O$."""),
    code("""class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_head = n_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, causal=False):
        B, T, D = x.shape
        # (B, T, D) -> (B, головы, T, d_head)
        split = lambda t: t.view(B, T, self.h, self.d_head).transpose(1, 2)
        q, k, v = split(self.W_q(x)), split(self.W_k(x)), split(self.W_v(x))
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
    code("""def sinusoidal_pe(T, d_model):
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

В статье 2017 года блок устроен так (нормализация стоит **после** сложения — об этом ещё поговорим в разделе 9):

```
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + FFN(x))
```"""),
    code("""class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff)      # расширяем
        self.down = nn.Linear(d_ff, d_model)    # сжимаем обратно

    def forward(self, x):
        return self.down(F.relu(self.up(x)))    # применяется к каждому токену отдельно

class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, causal=False):
        x = self.norm1(x + self.attn(x, causal))   # остаточная связь + нормализация
        x = self.norm2(x + self.ffn(x))
        return x

block = Block(d_model=16, n_heads=4, d_ff=64)
y = block(x + pe)
print("вход и выход блока одного размера:", tuple(x.shape), tuple(y.shape))
print("после LayerNorm у каждого токена среднее ≈ 0 и разброс ≈ 1:")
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

## 6. Сколько параметров в блоке

Возьмём размеры базовой модели из статьи: $d_{model} = 512$, 8 голов, $d_{ff} = 2048$."""),
    code("""def count(m):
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
