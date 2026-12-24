"""Build notebooks/15-reasoning.ipynb (section 16: reasoning models).

Run from the repo root:
    uv run --no-project --with nbformat python notebooks/build/build_15_reasoning.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import nbformat  # noqa: E402
from nbutil import build  # noqa: E402

OUT = Path(__file__).parents[1] / "15-reasoning.ipynb"

cells = [
    ("md", r"""
# Рассуждающие модели своими руками

Ноутбук к разделу 16 курса «LLM без магии».

1. **Цепочка рассуждений.** Спросим маленькую модель-ассистента о школьных задачах дважды: «ответь одним числом» и «подумай по шагам». Посмотрим, что даёт черновик.
2. **Голосование.** Попросим модель решить одну задачу несколько раз со случайным выбором токенов и выберем самый частый ответ.
3. **Игрушечный GRPO.** Обучим крошечную «модель» отвечать на примеры на сложение только по награде «верно / неверно» и увидим, на каких задачах она вообще чему-то учится.

Модель Qwen2.5-0.5B-Instruct знает английский лучше русского, поэтому задачи на английском. Всё работает на CPU; если хотите быстрее, включите GPU: «Среда выполнения → Сменить среду выполнения → T4». На CPU части 1 и 2 идут около 10–20 минут: модель пишет по несколько токенов в секунду. Часть 3 считается за секунды и от модели не зависит.
"""),
    ("code", r"""
import re, time, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).float().to(device).eval()
print("устройство:", device)
"""),
    ("md", r"""
## 1. Одним числом или по шагам

Восемь задач, в каждой два-три действия. Правильные ответы посчитаем прямо в Python, чтобы не ошибиться самим.

Функция `ask` заворачивает вопрос в шаблон чата (раздел 15) с одним из двух системных сообщений:

- **сразу** — «ответь только числом, без слов»;
- **по шагам** — «подумай шаг за шагом, в конце напиши Answer: число».

Выбор токенов жадный, без случайности. Ответом считаем последнее число в тексте модели.
"""),
    ("code", r"""
PROBLEMS = [
    ("A shop has 23 boxes with 12 pencils in each box. It sells 87 pencils. How many pencils are left?", 23 * 12 - 87),
    ("Tom has 3 times as many apples as Ann. Ann has 17 apples. Tom gives away 9 apples. How many apples does Tom have now?", 3 * 17 - 9),
    ("A train travels 64 km per hour for 3 hours and then 48 km per hour for 2 hours. How many km does it travel in total?", 64 * 3 + 48 * 2),
    ("A book costs 14 dollars and a pen costs 3 dollars. Mia buys 4 books and 6 pens. How much does she pay?", 4 * 14 + 6 * 3),
    ("There are 156 students. They are split into groups of 12. Each group needs 3 markers. How many markers are needed?", 156 // 12 * 3),
    ("A farmer has 45 chickens and 18 cows. How many legs do the animals have in total?", 45 * 2 + 18 * 4),
    ("Sara reads 25 pages a day for 6 days and then 40 pages a day for 3 days. How many pages does she read?", 25 * 6 + 40 * 3),
    ("A tank holds 500 liters. 135 liters are used on Monday and twice as much on Tuesday. How many liters are left?", 500 - 135 - 2 * 135),
]

SYSTEM = {
    "сразу": "Reply with the final number only. No words, no explanation.",
    "по шагам": "Think step by step, then write the final answer as 'Answer: <number>'.",
}

def last_number(text: str) -> float | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(nums[-1]) if nums else None

def ask(question: str, mode: str, n: int = 1, sample: bool = False, max_new_tokens: int = 300) -> list[str]:
    messages = [{"role": "system", "content": SYSTEM[mode]}, {"role": "user", "content": question}]
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=sample, num_return_sequences=n,
            temperature=0.8 if sample else None, top_p=None, top_k=None,
            pad_token_id=tok.eos_token_id,
        )
    return [tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]
"""),
    ("code", r"""
results = {"сразу": [], "по шагам": []}
for i, (question, answer) in enumerate(PROBLEMS, 1):
    for mode in results:
        start = time.time()
        reply = ask(question, mode, max_new_tokens=12 if mode == "сразу" else 300)[0]
        got = last_number(reply)
        results[mode].append(got == answer)
        print(f"задача {i}, {mode:8}: ответ {got}, верно {answer}, {time.time() - start:.0f} с")

for mode, ok in results.items():
    print(f"{mode}: решено {sum(ok)} из {len(ok)}")
"""),
    ("md", r"""
Посмотрим на одно рассуждение целиком: видно, как промежуточные числа записываются в текст и следующий шаг опирается на них.
"""),
    ("code", r"""
print(ask(PROBLEMS[0][0], "по шагам")[0])
"""),
    ("md", r"""
Что вы, скорее всего, видите: без рассуждения модель угадывает число «на глаз» и почти всегда промахивается, а с рассуждением решает большинство задач. Модель та же, веса те же, разница только в том, сколько токенов она успела написать до ответа. Каждый токен — ещё один проход через всю сеть, а записанные числа — черновик для следующих шагов.

У вас конкретные ответы могут отличаться: на разных версиях библиотек и разном железе жадный выбор иногда расходится в мелочах. Общая картина остаётся.

## 2. Голосование: спросить пять раз

Теперь включим случайный выбор токенов (температура 0,8) и попросим модель решить каждую задачу пять раз. Из каждого рассуждения возьмём итоговое число и выберем самое частое.

Чтобы не ждать долго, возьмём три задачи. Пять рассуждений одной задачи модель пишет параллельно, одним батчем.
"""),
    ("code", r"""
from collections import Counter

torch.manual_seed(0)
for question, answer in PROBLEMS[:3]:
    replies = ask(question, "по шагам", n=5, sample=True)
    answers = [last_number(r) for r in replies]
    vote, count = Counter(answers).most_common(1)[0]
    print(f"ответы: {answers}")
    print(f"  голосование: {vote} ({count} из 5), верно {answer}, отдельных верных: {sum(a == answer for a in answers)} из 5")
"""),
    ("md", r"""
Сравните долю верных среди отдельных рассуждений с ответом голосования. Голосование выигрывает, когда ошибки разбросаны по разным неверным ответам, а верный встречается чаще каждого из них, — ровно как в демке из урока 16.2.

## 3. Игрушечный GRPO: учимся только по награде

Настоящий GRPO на языковой модели требует видеокарты и часов. Но сама идея из урока 16.3 видна и на игрушке.

**«Модель».** Вопросы — все примеры вида $a + b$, где $a, b$ от 0 до 9. На каждый вопрос «модель» выбирает ответ от 0 до 18 по своим вероятностям. Вероятности задаются таблицей чисел-логитов через softmax (раздел 3): строка — вопрос, столбец — ответ. В начале таблица нулевая, и все 19 ответов равновероятны.

**Обучение.** Образцов правильных ответов нет. Есть только проверка: награда 1, если ответ верный, и 0, если нет. Как в GRPO:

1. на вопрос «модель» выдаёт группу из $G = 4$ ответов;
2. каждый получает награду;
3. преимущество $A_i = \dfrac{r_i - \text{mean}(r)}{\text{std}(r)}$, а если все награды в группе равны — ноль;
4. вероятность ответов с положительным преимуществом поднимаем, с отрицательным — опускаем.
"""),
    ("md", r"""
### Ваша функция

Шаг 3 — сердце GRPO: превратить награды группы в преимущества. Соберём его в функцию `advantages(rewards)`: она получает список наград одной группы и возвращает список преимуществ той же длины. Дальше обучение игрушечной «модели» идёт на ней.

Напишите её сами — это задача «преимущества GRPO» ([урок, шаг 5](https://stepik.org/lesson/2777920/step/5?unit=2819176) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах и напечатает, чья версия работает дальше.
"""),
    ("code", r'''
import math   # импорты оставьте
Vector = list[float]   # псевдоним типа оставьте

# ↓↓↓ вставьте сюда свою функцию advantages (вместо этой заготовки) ↓↓↓
def advantages(rewards: Vector) -> Vector:
    """Преимущества GRPO: (r - mean) / std; нули, если std = 0."""
    raise NotImplementedError
'''),
    ("code", r'''
# @title Наш вариант (раскройте, если не хотите писать сами)
import math

def _our_advantages(rewards: Vector) -> Vector:
    g = len(rewards)
    mean = sum(rewards) / g
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / g)
    if std == 0:
        return [0.0] * g
    return [(r - mean) / std for r in rewards]

def _same_numbers(x: Vector, y: Vector) -> bool:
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

_choose('advantages', _our_advantages, [([1.0, 0.0, 0.0, 0.0],), ([1.0, 1.0, 1.0, 1.0],), ([0.5, 1.0, 0.0, 0.25, 0.75],)], _same_numbers)
'''),
    ("code", r"""
import numpy as np

rng = np.random.default_rng(0)
QUESTIONS = [(a, b) for a in range(10) for b in range(10)]
N_ANSWERS = 19
G = 4
LR = 1.0

logits = np.zeros((len(QUESTIONS), N_ANSWERS))

def probs(q: int) -> np.ndarray:
    z = np.exp(logits[q] - logits[q].max())
    return z / z.sum()

def accuracy() -> float:
    return np.mean([probs(q)[a + b] for q, (a, b) in enumerate(QUESTIONS)])

history = []
for step in range(6001):
    q = rng.integers(len(QUESTIONS))
    a, b = QUESTIONS[q]
    p = probs(q)
    answers = rng.choice(N_ANSWERS, size=G, p=p)
    rewards = (answers == a + b).astype(float)
    adv = advantages(rewards.tolist())  # ваша функция (или наша): список из G преимуществ
    useless = int(not any(adv))         # вся группа верна или вся неверна: преимущества нулевые, учиться не на чем
    for ans, A in zip(answers, adv):
        grad = -p.copy()                # производная log p(ans) по логитам: one_hot(ans) - p
        grad[ans] += 1
        logits[q] += LR * A * grad / G
    history.append(useless)
    if step % 1000 == 0:
        recent = np.mean(history[-1000:])
        print(f"шаг {step:5}: средняя вероятность верного ответа {accuracy():.2f}, бесполезных групп за последние 1000 шагов {recent:.0%}")
"""),
    ("md", r"""
Посмотрите на последний столбец. В начале большинство групп бесполезны: верный ответ — один из 19, и чаще всего все четыре попытки промахиваются. Награды равны нулю, преимущества тоже, и модель не меняется. Учится она только на тех редких группах, где кому-то повезло. К концу снова почти все группы бесполезны, но уже по другой причине: модель отвечает верно, и все четыре награды равны единице. Хвалить не за что.

Посчитаем это точно. Если модель отвечает верно с вероятностью $p$, а попытки независимы, группа бесполезна, когда все $G$ попыток верны или все неверны:

$$P(\text{бесполезна}) = p^G + (1 - p)^G$$
"""),
    ("code", r"""
def useless_share(p: float, G: int = 4) -> float:
    return p ** G + (1 - p) ** G

for p in [0.05, 0.25, 0.75, 0.95]:
    print(f"p = {p:.2f}: бесполезных групп {useless_share(p):.1%}")
"""),
    ("md", r"""
Вот почему для обучения рассуждающих моделей задачи подбирают «по силам»: не слишком лёгкие и не безнадёжные. Лучше всего модель учится на задачах, которые решает *иногда*.

**Задание к уроку 16.3.** Не запуская код, посчитайте долю бесполезных групп при $p = 0{,}5$ и $G = 4$, а потом проверьте себя ячейкой выше.

## Попробуйте сами

- Добавьте свою задачу в `PROBLEMS` и сравните режимы «сразу» и «по шагам».
- Увеличьте `n` в голосовании до 10. Помогает ли голосование на задаче, где модель ошибается одинаково?
- В игрушечном GRPO поменяйте `G` на 16. Как изменится доля бесполезных групп в начале обучения и скорость роста точности? Почему?
"""),
]

if __name__ == "__main__":
    nb = build(OUT, cells)
    for c in nb.cells:                  # «Наш вариант» сворачивается в Colab
        if c.cell_type == "code" and c.source.startswith("# @title"):
            c.metadata["cellView"] = "form"
    nbformat.write(nb, OUT)
    print("written", OUT)
