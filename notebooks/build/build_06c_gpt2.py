import os
import sys
from nbutil import build, execute, outputs

PATH = "../06c-gpt2.ipynb"
cells = [
("md", """
# Контрольная точка: GPT-2 изнутри

Ноутбук к уроку 7.4 курса «LLM без магии».

GPT-2 (OpenAI, 2019) — модель, которую в своё время не стали выкладывать целиком, потому что она «слишком хорошо пишет». Сегодня её самая маленькая версия весит полгигабайта и запускается на любом ноутбуке. Загрузим её и найдём внутри всё, что мы собирали в разделах 6 и 7.

Видеокарта не нужна. Модель скачается с Hugging Face (около 550 МБ).
"""),
("code", """
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

model = GPT2LMHeadModel.from_pretrained("gpt2")
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model.eval()
cfg = model.config
print(f"слоёв (блоков): {cfg.n_layer}, голов: {cfg.n_head}, d_model: {cfg.n_embd}")
print(f"словарь: {cfg.vocab_size}, контекст: {cfg.n_positions} токенов")
"""),
("md", """
## 1. Сколько параметров

Посчитаем двумя способами: попросим PyTorch сложить размеры всех тензоров и посчитаем сами по конфигу.
"""),
("code", """
n_params = sum(p.numel() for p in model.parameters())
print(f"PyTorch: {n_params:,} параметров")
"""),
("md", r"""
Теперь по кусочкам, как в уроке 6.5. Обозначим $d$ = `n_embd`.

- Внимание: матрицы $W_Q, W_K, W_V$ размером $d \times d$ каждая плюс выходная проекция $d \times d$ — это $4d^2$ весов и $4d$ сдвигов.
- FFN: $d \to 4d \to d$ — это $8d^2$ весов и $4d + d$ сдвигов.
- Два LayerNorm по $2d$ чисел.

Итого блок: $12d^2 + 13d$. Плюс эмбеддинги токенов (`vocab × d`), позиций (`n_positions × d`) и последний LayerNorm. Выходной слой отдельных параметров не добавляет: его матрица — та же, что у эмбеддингов токенов.
"""),
("md", """
### Ваша функция

Главная формула этого ноутбука — `gpt2_params(n_layer, d, vocab, n_positions)`: по четырём числам она называет число параметров модели, не создавая её. Сначала мы сверим её с тем, что насчитал PyTorch, а потом применим к моделям, которые на ноутбуке не запустить.

Напишите её сами — это задача «сколько параметров у GPT-2» ([урок, шаг 3](https://stepik.org/lesson/2777858/step/3?unit=2819115) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
("code", '''
# ↓↓↓ вставьте сюда свою функцию gpt2_params (вместо этой заготовки) ↓↓↓
def gpt2_params(n_layer: int, d: int, vocab: int = 50257, n_positions: int = 1024) -> int:
    """Сколько всего параметров у GPT-2 с n_layer блоками и размером вектора d."""
    raise NotImplementedError
'''),
("code", '''
# @title Наш вариант (раскройте, если не хотите писать сами)
def _our_gpt2_params(n_layer: int, d: int, vocab: int = 50257, n_positions: int = 1024) -> int:
    attention = 4 * d * d + 4 * d             # W_Q, W_K, W_V и выходная проекция, с bias
    ffn = d * 4 * d + 4 * d + 4 * d * d + d   # d -> 4d -> d, с bias
    layernorms = 2 * (2 * d)                  # два LayerNorm: масштаб и сдвиг
    block = attention + ffn + layernorms
    return vocab * d + n_positions * d + n_layer * block + 2 * d   # + последний LayerNorm

_same_number = lambda x, y: x == y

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

_choose('gpt2_params', _our_gpt2_params, [(1, 4, 10, 8), (2, 8, 100, 16), (12, 768)], _same_number)
'''),
("code", """
def block_params(d: int) -> int:
    return 12 * d * d + 13 * d

by_formula = gpt2_params(cfg.n_layer, cfg.n_embd, cfg.vocab_size, cfg.n_positions)
print(f"По формуле: {by_formula:,}, совпадает с PyTorch: {by_formula == n_params}")
print(f"Один блок: {block_params(cfg.n_embd):,}")
print(f"Доля эмбеддингов токенов: {cfg.vocab_size * cfg.n_embd / n_params:.0%}")
print(f"Самая большая GPT-2 (48 слоёв, d = 1600): {gpt2_params(48, 1600):,}")
"""),
("md", """
Почти треть маленькой GPT-2 — это таблица эмбеддингов на 50 257 токенов. У больших моделей доля эмбеддингов гораздо меньше: блоки растут как $d^2$, а таблица — только как $d$.

В статье GPT-2 эта модель указана как 117M — потом выяснилось, что авторы ошиблись в подсчёте, и правильное число 124M. Ошибаются и в OpenAI.

## 2. Где что лежит

Посмотрим на имена и размеры тензоров первого блока.
"""),
("code", """
for name, p in model.named_parameters():
    if name.startswith("transformer.h.0.") or not name.startswith("transformer.h."):
        print(f"{name:35} {tuple(p.shape)}")
"""),
("md", r"""
- `wte` — эмбеддинги токенов (word token embeddings), `wpe` — обучаемые эмбеддинги позиций (word position embeddings).
- `h.0` … `h.11` — двенадцать блоков.
- `ln_1` и `ln_2` — LayerNorm перед вниманием и перед FFN, как в нашей мини-GPT.
- `attn.c_attn` — матрицы $W_Q, W_K, W_V$, склеенные в одну: $768 \to 3 \cdot 768 = 2304$. Головы получаются, когда результат режут на 12 кусков по 64.
- `mlp.c_fc` и `mlp.c_proj` — FFN: $768 \to 3072 \to 768$.
- `ln_f` — последний LayerNorm. Выходной матрицы в списке нет: модель использует `wte`.

## 3. Модель в деле

GPT-2 обучали на англоязычном WebText, поэтому пишет она по-английски. Будем выбирать следующий токен случайно по вероятностям — так же, как в нашей мини-GPT.
"""),
("code", """
torch.manual_seed(0)
prompt = "The best way to learn how neural networks work is"
ids = tok(prompt, return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=40, do_sample=True, top_k=0, pad_token_id=tok.eos_token_id)
print(tok.decode(out[0]))
"""),
("md", """
А по-русски? Посмотрим, сколько токенов занимает фраза и что модель пишет дальше.
"""),
("code", """
ru = "Мой дядя самых честных правил"
ids = tok(ru, return_tensors="pt").input_ids
print(f"Токенов: {ids.shape[1]}")
out = model.generate(ids, max_new_tokens=30, do_sample=True, top_k=0, pad_token_id=tok.eos_token_id)
print(tok.decode(out[0]))
"""),
("md", """
Русского в обучающих данных было мало, а каждая буква стоит токен-другой. Модель видела слишком мало примеров, чтобы выучить язык.

## 4. Что предсказывает модель

Модель на каждом шаге выдаёт вероятности для всех 50 257 токенов. Посмотрим на пять самых вероятных продолжений.
"""),
("code", """
ids = tok("The capital of France is", return_tensors="pt").input_ids
with torch.no_grad():
    logits = model(ids).logits[0, -1]
probs = torch.softmax(logits, dim=-1)
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode(int(i))!r:12} {p.item():.3f}")
"""),
("md", """
## 5. Прогноз на каждом слое

Вспомните поток из урока 6.4: вектор токена идёт по магистрали сквозь все 12 блоков, и каждый блок дописывает в него свою поправку. Прогноз модель делает только в самом конце: последний LayerNorm `ln_f`, потом выходная матрица (та же `wte`) — и 50 257 чисел, по одному на токен.

Но ничто не мешает проделать то же самое с потоком посередине: взять вектор после пятого блока, пропустить через `ln_f` и выходную матрицу и посмотреть, какое продолжение в нём «записано» к этому моменту. Приём называется **logit lens** («линза для логитов»). Его придумал автор под ником nostalgebraist в 2020 году ([пост на LessWrong](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)).

С флагом `output_hidden_states=True` модель возвращает поток после каждого блока: элемент 0 — эмбеддинги на входе, элементы 1–12 — выходы блоков. К последнему модель уже сама применила `ln_f`, поэтому его не трогаем.
"""),
("code", """
def lens(prompt: str, m=model, t=tok, final_norm=None) -> None:
    # Печатает самое вероятное продолжение, если «прочитать» поток после каждого блока.
    final_norm = final_norm or m.transformer.ln_f
    ids = t(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        hidden = m(ids, output_hidden_states=True).hidden_states  # (блоков + 1) тензоров [1, T, d]
        for layer in range(1, len(hidden)):
            h = hidden[layer][0, -1]                 # поток последнего токена
            if layer < len(hidden) - 1:              # к выходу последнего блока норма уже применена
                h = final_norm(h)
            probs = torch.softmax(m.lm_head(h), dim=-1)
            p, i = probs.max(dim=-1)
            print(f"после блока {layer:2}: {t.decode(int(i))!r:14} {p.item():4.0%}")

lens("One, two, three, four,")
"""),
("md", """
С четвёртого по девятый блок модель почти уверена в « etc»: она уже поняла, что идёт перечисление, но ещё не «посчитала», что дальше. На десятом блоке ответ резко меняется на « five». Попробуем пример, где нужно знание о мире.
"""),
("code", """
lens("The Eiffel Tower is located in the city of")
"""),
("md", """
Первые блоки предлагают служебное « the», середина перебирает города — Rome, London, — и только к концу побеждает « Paris». Похоже, ответ действительно «вызревает» по слоям: ранние блоки разбираются с грамматикой, поздние достают факты.

Оговорка: линза — грубый инструмент. Промежуточные слои никто не учил «говорить» на языке выходной матрицы, просто у GPT-2 это получается неплохо. У многих современных моделей первые слои через линзу показывают мусор.

## 6. Выключаем головы по одной

В уроке 6.2 мы говорили, что разные головы внимания смотрят на текст по-разному. Проверим это опытом: будем выключать по одной голове и смотреть, что сломалось.

Задача — повтор. Возьмём 30 случайных токенов и повторим их дважды. Первую половину угадать невозможно: токены случайные. А вторую можно, если заметить, что текст повторяется, и копировать.
"""),
("code", """
torch.manual_seed(0)
first = torch.randint(1000, 20000, (1, 30))
rep = torch.cat([first, first], dim=1)          # [1, 60]: те же 30 токенов дважды
print(tok.decode(rep[0, :12]), "…")

def copy_score(off=None) -> tuple[float, float]:
    # Средняя вероятность правильного следующего токена в первой и во второй половине.
    # off = (блок, голова) — какую голову выключить; None — ничего не выключать.
    hook = None
    if off is not None:
        layer, head = off
        def zero_head(module, args):
            x = args[0].clone()
            x[..., head * 64:(head + 1) * 64] = 0   # 64 числа этой головы
            return (x,)
        hook = model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(zero_head)
    with torch.no_grad():
        probs = torch.softmax(model(rep).logits[0], dim=-1)   # [60, 50257]
    if hook is not None:
        hook.remove()
    right = probs[:-1].gather(1, rep[0, 1:, None])[:, 0]       # вероятность настоящего следующего токена
    return right[:29].mean().item(), right[30:].mean().item()

p1, p2 = copy_score()
print(f"первая половина: {p1:.1%}, вторая: {p2:.1%}")
"""),
("md", r"""
Модель отлично копирует. Теперь выключим каждую из $12 \times 12 = 144$ голов по очереди. Выходы голов — 12 кусков по 64 числа, склеенные в вектор из 768, — попадают в выходную проекцию `c_proj`. Перед ней мы и обнулим кусок одной головы. Делает это «крючок» (hook): PyTorch вызывает нашу функцию прямо перед `c_proj` и подставляет то, что она вернула.
"""),
("code", """
results = []
for layer in range(12):
    for head in range(12):
        results.append((copy_score((layer, head))[1], layer, head))
results.sort()

quiet = sum(abs(score - p2) < 0.01 for score, _, _ in results)
print(f"голов, без которых вторая половина меняется меньше чем на 1 п.п.: {quiet} из 144")
print("сильнее всего мешает выключение:")
for score, layer, head in results[:5]:
    print(f"  голова {layer}.{head}: {score:.1%} вместо {p2:.1%}")
"""),
("md", r"""
Больше половины голов поодиночке почти ни на что не влияют: у модели много дублирования. А без головы 5.1 точность падает сильнее всего (счёт с нуля: это голова номер 1 в шестом блоке). В пятёрке есть и 5.5. Головы блока 0 — особый случай: их выключение портит и любые другие задачи, похоже, они делают черновую работу для всех.

Посмотрим, куда смотрит голова 5.5. Посчитаем её внимание так же, как вы делали в разделе 5: $Q K^\top / \sqrt{64}$, маска, softmax. На вход внимания шестого блока (в коде `h[5]`) подаётся поток после пятого, пропущенный через `ln_1`.
"""),
("code", """
import matplotlib.pyplot as plt

layer, head = 5, 5
block = model.transformer.h[layer]
with torch.no_grad():
    stream = model(rep, output_hidden_states=True).hidden_states[layer][0]   # [60, 768]
    q, k, v = block.attn.c_attn(block.ln_1(stream)).split(768, dim=-1)
    q, k = q[:, head * 64:(head + 1) * 64], k[:, head * 64:(head + 1) * 64]
    scores = q @ k.T / 64 ** 0.5
    future = torch.triu(torch.ones(60, 60, dtype=torch.bool), diagonal=1)
    attn = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)  # [60, 60]

plt.imshow(attn, cmap="viridis")
plt.xlabel("на какой токен смотрит"); plt.ylabel("какой токен смотрит")
plt.title(f"голова {layer}.{head}"); plt.show()

# Токен i во второй половине: его прошлое вхождение — i - 30, следующий за ним — i - 29.
hits = sum(int(attn[i].argmax()) == i - 29 for i in range(31, 60))
print(f"смотрит на токен после прошлого вхождения: в {hits} позициях из 29")
"""),
("md", """
На картинке — косая полоса во второй половине. Каждый токен второй половины смотрит не на своего двойника из первой половины, а на токен **сразу после** него. То есть голова отвечает на вопрос: «что шло за мной в прошлый раз?» Дальше остаётся скопировать этот токен в прогноз.

Такие головы называют **индукционными**. Их описали исследователи Anthropic в статье [«In-context Learning and Induction Heads»](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Olsson et al., 2022) и показали, что это один из механизмов обучения в контексте — о нём следующий урок.

## 7. Попробуйте сами


- Посчитайте функцией `gpt2_params` число параметров самой большой GPT-2: 48 слоёв, $d = 1600$. Сравните с «1,5 млрд» из статьи.
- Загрузите `gpt2-medium` вместо `gpt2` и проверьте формулу на ней.
- Поменяйте затравку в разделе 4 и посмотрите, насколько модель уверена в разных фактах.
- Наведите линзу на свои затравки. На каком блоке появляется ответ на простой вопрос, а на каком — на сложный?
- Посмотрите, что линза покажет у современной многоязычной модели, которая знает русский. Загрузите Qwen2.5-0.5B (около 1 ГБ):
  ```python
  from transformers import AutoModelForCausalLM, AutoTokenizer
  qwen = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
  qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
  lens("Раз, два, три, четыре,", qwen, qwen_tok, qwen.model.norm)
  ```
  У Qwen свой последний слой нормализации — `model.norm`, это RMSNorm из раздела 10. Обратите внимание, на каком языке «думают» слои 20–23.
- Выключите голову 5.5 или 5.1 и проверьте, как GPT-2 продолжает текст с повтором осмысленных слов, например `"Mr. Dursley, Mr. Potter, Mr. Weasley. Mr. Dursley, Mr. Potter, Mr."`.
"""),
]
build(PATH, cells)
if "--run" in sys.argv:
    nb = execute(PATH, cwd=os.environ.get("NB_RUN_DIR", "."))   # where onegin.txt is cached
    for i, t in outputs(nb):
        print(f"[{i}]", t[:2500])
