"""Builds notebooks/03-char-rnn.ipynb (section 3: recurrent networks). Student-facing text is Russian."""
import sys

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Рекуррентная сеть на «Онегине»

Ноутбук к разделу 3 курса «LLM без магии».

В разделе 1 мы считали n-граммы, в разделе 2 обучили модель Бенджио с окном фиксированной длины. Теперь — рекуррентная сеть: она читает текст по одному символу и носит с собой **скрытое состояние** — «записную книжку», куда складывает всё прочитанное. Окна нет: в принципе она может помнить сколь угодно далёкое прошлое.

Запускайте ячейки по очереди: `Shift+Enter`. Обучение занимает несколько минут на обычном процессоре Colab. Непонятная строчка — смело спрашивайте ИИ-ассистента, что она делает."""),
    md("## 1. Текст, словарь, обучение и проверка"),
    code("""import os, math, time, urllib.request
import torch
import torch.nn as nn

DATA_URL = "https://kmsint.github.io/llm-course-materials/data/onegin.txt"
if not os.path.exists("onegin.txt"):
    urllib.request.urlretrieve(DATA_URL, "onegin.txt")
text = open("onegin.txt", encoding="utf-8").read().lower()

vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}
V = len(vocab)

# Главы 1-7 - обучение, глава 8 - проверка (как в уроке 1.4)
split = text.index("глава восьмая")
train_ids = torch.tensor([stoi[c] for c in text[:split]])
test_ids = torch.tensor([stoi[c] for c in text[split:]])
print(f"Словарь: {V} символов; обучение: {len(train_ids):,}; проверка: {len(test_ids):,}")"""),
    md("""## 2. Точка отсчёта: биграммы

Чтобы было с чем сравнивать, посчитаем perplexity биграммной модели на главе 8. Невиданным парам дадим маленькую вероятность (сглаживание из урока 1.5), иначе perplexity была бы бесконечной."""),
    code("""counts = torch.ones(V, V)          # +1 к каждой паре: сглаживание
for a, b in zip(train_ids[:-1], train_ids[1:]):
    counts[a, b] += 1
probs = counts / counts.sum(dim=1, keepdim=True)
nll = -torch.log(probs[test_ids[:-1], test_ids[1:]]).mean()
print(f"Биграммы: кросс-энтропия {nll:.3f}, perplexity {math.exp(nll):.2f}")"""),
    md("""## 3. Один шаг рекуррентной сети руками

Вся рекуррентная сеть — это одна формула, которая повторяется на каждом символе:

$$h_t = \\tanh(W_x x_t + W_h h_{t-1} + b)$$

- $x_t$ — текущий символ (здесь — его эмбеддинг);
- $h_{t-1}$ — скрытое состояние после предыдущего символа;
- $W_x$, $W_h$, $b$ — веса, **одни и те же на каждом шаге**.

Прогоним слово «онегин» через сеть со случайными весами и посмотрим, как меняется состояние."""),
    code("""torch.manual_seed(0)
E, H = 8, 6                       # размер эмбеддинга и скрытого состояния - крошечные, для наглядности
emb = torch.randn(V, E)
W_x, W_h, b = torch.randn(H, E) * 0.5, torch.randn(H, H) * 0.5, torch.zeros(H)

h = torch.zeros(H)                # пустая записная книжка
for ch in "онегин":
    x = emb[stoi[ch]]
    h = torch.tanh(W_x @ x + W_h @ h + b)
    print(ch, [round(v, 2) for v in h.tolist()])"""),
    md("""Состояние после «н» в конце зависит от **всех** букв слова: каждая оставила в нём след. Сколько бы символов ни было, состояние остаётся вектором той же длины $H$ — в этом и сила, и слабость рекуррентной сети.

## 4. Модель

PyTorch уже умеет делать этот цикл быстро: `nn.RNN`. Вокруг него — те же детали, что у модели Бенджио: эмбеддинги на входе и линейный слой с softmax на выходе. Параметр `kind` пригодится в конце, когда мы заменим простую ячейку на LSTM."""),
    code("""class CharRNN(nn.Module):
    def __init__(self, kind="rnn", emb=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        cell = {"rnn": nn.RNN, "lstm": nn.LSTM}[kind]
        self.rnn = cell(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, V)

    def forward(self, ids, state=None):
        h, state = self.rnn(self.emb(ids), state)
        return self.out(h), state   # оценки следующего символа на каждой позиции

def count_params(m):
    return sum(p.numel() for p in m.parameters())

model = CharRNN("rnn")
for name, p in model.named_parameters():
    print(f"{name:20s} {tuple(p.shape)}")
print("Всего параметров:", count_params(model))"""),
    md("""Обратите внимание: у `rnn.weight_hh_l0` размер 128×128 — это $W_h$, «как старое состояние влияет на новое». PyTorch хранит два вектора смещения (`bias_ih` и `bias_hh`) вместо одного $b$: так исторически устроена библиотека, на смысл это не влияет.

## 5. Обучение

Берём из текста случайные куски по 64 символа и учим предсказывать каждый следующий символ — как в разделе 2, только теперь на каждой позиции сеть помнит весь кусок до неё.

Две новые детали:
- **Adam** — улучшенный градиентный спуск, подробно о нём в разделе 7;
- **обрезка градиента** (`clip_grad_norm_`) — защита от взрывающихся градиентов из урока 3.3."""),
    code("""def batches(ids, batch=32, seq=64):
    starts = torch.randint(0, len(ids) - seq - 1, (batch,))
    x = torch.stack([ids[s:s + seq] for s in starts])
    y = torch.stack([ids[s + 1:s + seq + 1] for s in starts])
    return x, y

@torch.no_grad()
def test_perplexity(model, seq=64):
    # Читаем главу 8 подряд, передавая состояние из куска в кусок.
    model.eval()
    state, total, n = None, 0.0, 0
    for s in range(0, len(test_ids) - 1, seq):
        x = test_ids[s:s + seq][None]
        y = test_ids[s + 1:s + seq + 1][None]
        x = x[:, :y.shape[1]]
        logits, state = model(x, state)
        total += nn.functional.cross_entropy(logits[0], y[0], reduction="sum").item()
        n += y.shape[1]
    model.train()
    return math.exp(total / n)

def train(model, steps=1500, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = batches(train_ids)
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 300 == 0:
            print(f"шаг {step}: лосс {loss.item():.3f}, perplexity на главе 8 {test_perplexity(model):.2f}, {time.time() - t0:.0f} с")

torch.manual_seed(0)
model = CharRNN("rnn")
train(model)"""),
    md("""Сравните perplexity с биграммами из пункта 2: сеть, которая видит весь прошлый текст, колеблется между гораздо меньшим числом вариантов.

## 6. Генерация

Даём сети начало и дальше, как в демке из урока 0.4, на каждом шаге выбираем следующий символ по вероятностям и подаём его обратно. Только теперь сеть не перечитывает весь текст — она обновляет своё состояние."""),
    code("""@torch.no_grad()
def generate(model, start="мой дядя ", n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    ids = torch.tensor([[stoi[c] for c in start]])
    logits, state = model(ids)
    out = start
    for _ in range(n):
        p = torch.softmax(logits[0, -1], dim=-1)
        nxt = torch.multinomial(p, 1, generator=g)
        out += itos[nxt.item()]
        logits, state = model(nxt[None], state)
    model.train()
    return out

print(generate(model))"""),
    md("""Многие слова стали настоящими, появилась пунктуация и ритм строк. Но связного смысла на протяжении строфы нет: о том, что было 50 символов назад, сеть помнит плохо. Почему — разбираем в уроке 3.3.

## 7. Задание: LSTM

Замените простую ячейку на LSTM из урока 3.4 и обучите заново. Сравните число параметров, perplexity и сгенерированный текст."""),
    code("""torch.manual_seed(0)
lstm = CharRNN("lstm")
print("Параметров у LSTM:", count_params(lstm), "против", count_params(model), "у простой RNN")
train(lstm)
print(generate(lstm))"""),
    md("""У LSTM в 4 раза больше весов в рекуррентном слое: на каждый вентиль свой набор $W_x$, $W_h$, $b$. Обычно она учится быстрее и помнит дальше.

## Попробуйте сами

- Увеличьте `steps` в `train` и посмотрите, как меняется perplexity.
- Поменяйте `hidden` на 64 или 256. Что происходит с качеством и скоростью?
- Начните генерацию с другой строки, например `"татьяна "`."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": []}
nbf.write(nb, sys.argv[1])
