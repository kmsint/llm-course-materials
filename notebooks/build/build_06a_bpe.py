import os
import sys
from nbutil import build, execute, outputs

PATH = "../06a-bpe.ipynb"
cells = [
("md", """
# BPE: склеиваем частые пары

Ноутбук к уроку 7.2 курса «LLM без магии».

В разделе 2 токеном был один символ, и текст получался длинным. Здесь мы обучим токенизатор **BPE** (byte pair encoding) на «Евгении Онегине»: он раз за разом находит самую частую пару соседних токенов и склеивает её в новый токен. Потом сравним наш игрушечный токенизатор с настоящими токенизаторами GPT.

Запускайте ячейки по очереди: `Shift+Enter`.
"""),
("code", """
import os, re, urllib.request
from collections import Counter

DATA_URL = "https://kmsint.github.io/llm-course-materials/data/onegin.txt"
if not os.path.exists("onegin.txt"):
    urllib.request.urlretrieve(DATA_URL, "onegin.txt")

text = open("onegin.txt", encoding="utf-8").read().lower()
print(f"Символов в тексте: {len(text):,}")
print(f"Разных символов: {len(set(text))}")
"""),
("md", """
## 1. Делим текст на слова

BPE склеивает токены только **внутри** слова: склейка через границу слов дала бы токены вроде «а д», которые почти никогда не пригодятся. Поэтому сначала режем текст на кусочки: слово вместе с пробелом перед ним, знаки препинания, переносы строк. Так же поступает токенизатор GPT-2.

Одинаковых слов в тексте много, поэтому храним не сам текст, а словарь «слово → сколько раз встретилось»: это ускоряет подсчёт в сотни раз.
"""),
("code", """
PAT = re.compile(r" ?\\w+| ?[^\\w\\s]+|\\s+")   # слово с пробелом впереди | знаки | пробелы и переносы

pieces = PAT.findall(text)
print(pieces[:12])

words = Counter(pieces)
print(f"Кусочков всего: {len(pieces):,}, разных: {len(words):,}")

# корпус: список пар (токены слова, сколько раз слово встречается); пока токены — отдельные символы
corpus = [(list(w), c) for w, c in words.items()]
"""),
("md", """
## 2. Одна склейка

Считаем все пары соседних токенов (с учётом того, сколько раз встречается слово) и склеиваем самую частую пару во всех словах. Сначала посмотрим на счётчик пар.
"""),
("code", """
def pair_counts(corpus: list[tuple[list[str], int]]) -> Counter[tuple[str, str]]:
    pc = Counter()
    for tokens, c in corpus:
        for a, b in zip(tokens, tokens[1:]):
            pc[a, b] += c
    return pc

def n_tokens(corpus: list[tuple[list[str], int]]) -> int:
    return sum(len(tokens) * c for tokens, c in corpus)

pc = pair_counts(corpus)
print("Самые частые пары:", pc.most_common(5))
"""),
("md", """
Самая частая пара — пробел и «с»: с этой буквы начинается много слов («с», «свой», «сердце»…). Пробел в начале токена — нормальное дело: так токенизатор помнит, что здесь начинается слово.

### Ваша функция

Главная функция этого ноутбука — `bpe_merge(words)`: один шаг BPE. Она считает пары, выбирает самую частую (при равенстве — ту, что встретилась первой) и склеивает её во всех словах. Весь обучающий цикл ниже — это она, вызванная 500 раз.

Напишите её сами — это задача «одна склейка BPE» ([урок, шаг 6](https://stepik.org/lesson/2777856/step/6?unit=2819113) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
("code", """
from collections import Counter   # импорты оставьте
Pair = tuple[str, str]   # псевдонимы типов оставьте
Words = list[tuple[list[str], int]]

# ↓↓↓ вставьте сюда свою функцию bpe_merge (вместо этой заготовки) ↓↓↓
def bpe_merge(words: Words) -> tuple[Pair | None, Words]:
    \"\"\"words: список пар (tokens, count). Вернуть (pair или None, new_words).\"\"\"
    raise NotImplementedError
"""),
("code", """
# @title Наш вариант (раскройте, если не хотите писать сами)
from collections import Counter

def _our_bpe_merge(words: Words) -> tuple[Pair | None, Words]:
    counts = Counter()
    first_seen = {}
    for tokens, count in words:
        for pair in zip(tokens, tokens[1:]):
            counts[pair] += count                      # слово встречается count раз
            first_seen.setdefault(pair, len(first_seen))
    if not counts:
        return None, words
    # самая частая пара; при равенстве — та, что встретилась раньше
    best = max(counts, key=lambda p: (counts[p], -first_seen[p]))
    merged = []
    for tokens, count in words:
        out, i = [], 0
        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best:
                out.append(tokens[i] + tokens[i + 1])   # склеенный токен дальше не участвует
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        merged.append((out, count))
    return best, merged

def _same_merge(x: tuple[Pair | None, Words], y: tuple[Pair | None, Words]) -> bool:
    try:
        (px, wx), (py, wy) = x, y
        norm = lambda ws: [(list(t), c) for t, c in ws]
        return (px is None) == (py is None) and (px is None or tuple(px) == tuple(py)) and norm(wx) == norm(wy)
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

_choose('bpe_merge', _our_bpe_merge, [
    ([(["м", "а", "м", "а"], 4), (["р", "а", "м", "а"], 3), (["м", "а", "к"], 2)],),
    ([(["а", "а", "а"], 1)],),
    ([(["а", "б"], 2), (["в", "г"], 2)],),
    ([(["а", "б"], 1), (["в", "г"], 5)],),
], _same_merge)
"""),
("md", """
## 3. Обучаем 500 склеек

Каждая склейка добавляет в словарь один токен. Следим, как сокращается текст и когда появляются целые слова. Займёт секунд 15–30.
"""),
("code", """
N_MERGES = 500
merges = []
for step in range(1, N_MERGES + 1):
    before = corpus
    pair, corpus = bpe_merge(corpus)
    if pair is None:
        break
    merges.append(tuple(pair))
    new_token = pair[0] + pair[1]
    if step <= 10 or step % 100 == 0:
        print(f"шаг {step:3}: {pair[0]!r} + {pair[1]!r} -> {new_token!r} ({pair_counts(before)[tuple(pair)]} раз), токенов в тексте: {n_tokens(corpus):,}")
    if new_token == " онегин":
        print(f"шаг {step:3}: появился токен {new_token!r}")

print(f"\\nСимволов: {len(text):,}, токенов после {N_MERGES} склеек: {n_tokens(corpus):,}")
print(f"В среднем символов на токен: {len(text) / n_tokens(corpus):.2f}")
"""),
("md", """
## 4. Токенизируем новый текст

Чтобы разрезать любую строку, повторяем выученные склейки **в том же порядке**, в каком их выучили.
"""),
("code", """
def encode(s: str) -> list[str]:
    tokens = []
    for piece in PAT.findall(s.lower()):
        w = list(piece)
        for a, b in merges:
            i, out = 0, []
            while i < len(w):
                if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            w = out
        tokens.extend(w)
    return tokens

line = "мой дядя самых честных правил"
toks = encode(line)
print(toks)
print(f"Символов: {len(line)}, токенов: {len(toks)}")
"""),
("md", """
**Задание к уроку.** Посмотрите, на сколько токенов строка «мой дядя самых честных правил» режется после 500 склеек. А теперь поменяйте `N_MERGES` в разделе 3 на 1000, перезапустите ячейки разделов 3 и 4 и посчитайте токены снова. Сколько их стало?

Попробуйте закодировать слово, которого нет в романе, например «нейросеть». Оно всё равно разрежется — на кусочки поменьше. Незнакомых слов у BPE не бывает: в худшем случае слово распадётся на отдельные символы.
"""),
("code", """
print(encode("нейросеть"))
print(encode("онегин и ленский"))
"""),
("md", """
## 5. Настоящие токенизаторы GPT

Библиотека `tiktoken` содержит токенизаторы моделей OpenAI. Сравним три поколения: GPT-2 (2019), GPT-4 (2023) и GPT-4o (2024). У них словари из 50 257, 100 277 и 200 019 токенов.
"""),
("code", """
!pip -q install tiktoken
"""),
("code", """
import tiktoken

lines = ["Мой дядя самых честных правил", "My uncle, man of firm convictions"]
for name in ["gpt2", "cl100k_base", "o200k_base"]:
    enc = tiktoken.get_encoding(name)
    counts = [len(enc.encode(s)) for s in lines]
    print(f"{name:12} словарь {enc.n_vocab:7,}: по-русски {counts[0]:2} токенов, по-английски {counts[1]} токенов")
"""),
("md", """
Английская строка во всех трёх токенизаторах занимает 7 токенов: почти каждое слово — один токен. Русская у GPT-2 разваливается на 33 кусочка. Почему так много? Посмотрим на сами токены.
"""),
("code", """
enc = tiktoken.get_encoding("gpt2")
for t in enc.encode("Мой дядя")[:8]:
    print(t, enc.decode_single_token_bytes(t))
"""),
("md", """
Токенизатор GPT-2 работает не с символами, а с **байтами**. Русская буква в кодировке UTF-8 занимает два байта, и в словаре GPT-2 почти нет склеек для русского: его обучали на англоязычном WebText. Поэтому некоторые буквы режутся пополам — один токен содержит половину буквы. Зато у байтового BPE не бывает незнакомых символов вообще: любой текст — это последовательность из 256 возможных байтов.

У новых токенизаторов словарь больше и обучен на многоязычных данных, поэтому русский текст стал короче. Но он всё ещё дороже английского.

## 6. Попробуйте сами

- Поменяйте `N_MERGES` на 1000 и посмотрите, как изменится число символов на токен.
- Найдите, на каком шаге в словаре появляются « татьяна» и « ленский».
- Сравните, сколько токенов занимает у `o200k_base` ваш любимый абзац по-русски и его перевод на английский.
"""),
]
build(PATH, cells)
if "--run" in sys.argv:
    nb = execute(PATH, cwd=os.environ.get("NB_RUN_DIR", "."))   # where onegin.txt is cached
    for i, t in outputs(nb):
        print(f"[{i}]", t[:1500])
