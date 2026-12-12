import os
import sys
import nbformat
from nbutil import build, execute, outputs

PATH = "../16a-agent-loop.ipynb"
cells = [
("md", """
# Агент своими руками

Ноутбук к уроку 17.2 курса «LLM без магии».

Соберём настоящего агента: маленькая открытая модель, два инструмента (калькулятор и чтение файла) и цикл из урока. Никаких платных ключей: модель Qwen2.5-0.5B-Instruct скачается с Hugging Face (около 1 ГБ) и работает даже на процессоре — шаг агента занимает от нескольких секунд до минуты. С видеокартой (в Colab: «Среда выполнения → Сменить среду выполнения → T4 GPU») всё в разы быстрее.

Модель крошечная, и это нарочно: на ней хорошо видно и то, как агент устроен, и то, где он ошибается.
"""),
("code", """
import json, re, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # попробуйте и "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device)
print("устройство:", device)
"""),
("md", """
## 1. Инструменты — это обычные функции

Описание инструмента модель прочитает в контексте. Здесь его соберут из имени функции, её аргументов и документации.
"""),
("code", '''
def calculator(expression: str) -> str:
    """Вычисляет арифметическое выражение и возвращает точный результат.

    Args:
        expression: выражение на Python, например 2 * (3 + 4)
    """
    return str(eval(expression, {"__builtins__": {}}))


def read_file(path: str) -> str:
    """Читает текстовый файл и возвращает его содержимое.

    Args:
        path: путь к файлу
    """
    with open(path, encoding="utf-8") as f:
        return f.read()


TOOLS = {"calculator": calculator, "read_file": read_file}

with open("notes.txt", "w", encoding="utf-8") as f:
    f.write("Встреча с заказчиком: вторник, 15:00\\nБюджет проекта: 1 250 000 рублей\\nСрок сдачи: 20 декабря\\n")
'''),
("md", """
## 2. Что на самом деле читает модель

Шаблон чата (урок 15.2) превращает описания инструментов и сообщения в один длинный текст. Посмотрим на него глазами: так выглядит контекст агента до того, как вы что-то спросили.
"""),
("code", """
messages = [{"role": "user", "content": "Сколько будет 123456 * 789012?"}]
prompt = tok.apply_chat_template(messages, tools=list(TOOLS.values()), add_generation_prompt=True, tokenize=False)
print(prompt)
print("токенов в контексте:", len(tok(prompt).input_ids))
"""),
("md", """
Найдите в тексте:

- блок `<tools>` — описания инструментов в формате JSON. Они будут лежать в контексте на **каждом** шаге;
- инструкцию, как звать инструмент: модель должна написать JSON между `<tool_call>` и `</tool_call>`;
- служебные токены `<|im_start|>` и `<|im_end|>`, которыми размечены роли.

Модель не знает, что такое «инструмент». Она знает, что после такого текста правдоподобно написать `<tool_call>` — её этому научили (урок 17.1).
"""),
("md", """
## 3. Цикл агента

Тот же цикл, что в уроке, только настоящий. Харнесс здесь — это всё, кроме одной строки `model.generate`: он собирает контекст, ищет в ответе вызовы, выполняет их, ловит ошибки и считает токены.
"""),
("md", r"""
### Ваша функция

Сердце харнесса — исполнение вызовов: взять то, что написала модель, найти нужную функцию, позвать её и вернуть модели результат — или текст ошибки, если что-то пошло не так. Соберём это в функцию `run_tool_calls(tool_calls, tools)`: она получает список вызовов и словарь инструментов и возвращает сообщения `role: tool`, по одному на вызов. Цикл агента ниже работает на ней.

Напишите её сами — это задача «исполнить вызовы инструментов» ([урок, шаг 3](https://stepik.org/lesson/2777924/step/3?unit=2819180) на Stepik) — или вместе с ИИ-ассистентом, и вставьте в ячейку ниже вместо заготовки. Не хотите писать — ничего страшного: запустите ячейки как есть, и ячейка «Наш вариант» подставит готовую функцию. Она же проверит вашу на нескольких примерах (в том числе на сломанных вызовах) и напечатает, чья версия работает дальше.
"""),
("code", r'''
import json   # импорты оставьте
ToolCall = dict[str, str]   # псевдонимы типов оставьте
Message = dict[str, str]

# ↓↓↓ вставьте сюда свою функцию run_tool_calls (вместо этой заготовки) ↓↓↓
def run_tool_calls(tool_calls: list[ToolCall], tools: dict) -> list[Message]:
    """Исполнить вызовы и вернуть сообщения role=tool, по одному на вызов."""
    raise NotImplementedError
'''),
("code", r'''
# @title Наш вариант (раскройте, если не хотите писать сами)
import json

def _our_run_tool_calls(tool_calls: list[ToolCall], tools: dict) -> list[Message]:
    messages = []
    for call in tool_calls:
        name = call["name"]
        if name not in tools:
            content = f"ошибка: нет инструмента {name}"
        else:
            try:
                args = json.loads(call["arguments"])
            except json.JSONDecodeError:
                content = "ошибка: аргументы не JSON"
            else:
                try:
                    content = str(tools[name](**args))
                except Exception as e:
                    content = f"ошибка: {e}"
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
    return messages

def _same_messages(x: list[Message], y: list[Message]) -> bool:
    return x == y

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

_cases = [
    ([{"id": "c1", "name": "calculator", "arguments": '{"expression": "2 * (3 + 4)"}'}], TOOLS),
    ([{"id": "c2", "name": "calculator", "arguments": '{"expression": "1 / 0"}'},
      {"id": "c3", "name": "search", "arguments": '{"q": "погода"}'},
      {"id": "c4", "name": "calculator", "arguments": '{"expression": '}], TOOLS),
]
_choose('run_tool_calls', _our_run_tool_calls, _cases, _same_messages)
'''),
("code", """
def generate(messages: list[dict[str, str]], max_new_tokens: int = 200) -> tuple[str, int]:
    prompt = tok.apply_chat_template(messages, tools=list(TOOLS.values()), add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), ids.shape[1]


def run_agent(task: str, system: str | None = None, max_steps: int = 6) -> list[dict[str, str]]:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": task}]
    total_input = 0
    for step in range(1, max_steps + 1):
        t0 = time.time()
        reply, n_input = generate(messages)
        total_input += n_input
        print(f"--- шаг {step}: модель прочитала {n_input} токенов ({time.time() - t0:.0f} с)")
        print(reply.strip())
        messages.append({"role": "assistant", "content": reply})

        calls = re.findall(r"<tool_call>\\s*(\\{.*?\\})\\s*</tool_call>", reply, re.S)
        if not calls:                      # вызовов нет — это финальный ответ
            break
        tool_calls = []
        for i, raw in enumerate(calls):    # то, что написала модель, -> вызовы в формате API
            try:
                call = json.loads(raw)
                tool_calls.append({"id": f"call_{step}_{i}", "name": call["name"],
                                   "arguments": json.dumps(call["arguments"], ensure_ascii=False)})
            except Exception:              # сломан сам JSON вызова: отдаём его как есть, ошибку «аргументы не JSON» вернёт run_tool_calls
                m = re.search(r'"name"\\s*:\\s*"([^"]+)"', raw)
                tool_calls.append({"id": f"call_{step}_{i}", "name": m.group(1) if m else "unknown", "arguments": raw})
        for raw, msg in zip(calls, run_tool_calls(tool_calls, TOOLS)):   # ваша функция (или наша)
            print(f"    [харнесс] {raw.strip()} -> {msg['content']!r}")
            messages.append({"role": "tool", "content": msg["content"]})
    print(f"\\nВсего входных токенов за {step} шаг(а): {total_input}")
    return messages
"""),
("md", """
## 4. Простая задача: один вызов
"""),
("code", """
_ = run_agent("Сколько будет 123456 * 789012?")
print("\\nПроверка:", 123456 * 789012)
"""),
("md", """
Модель написала вызов, харнесс посчитал, результат вернулся в контекст, и на втором шаге модель прочитала всё заново — уже вместе с результатом. Входных токенов на втором шаге больше: контекст только растёт.
"""),
("md", """
## 5. Задача в два шага: прочитать файл и посчитать
"""),
("code", """
task = ("В файле notes.txt записан бюджет проекта. Сколько это будет, если бюджет увеличить на 15%? "
        "Прочитай файл и посчитай калькулятором.")
_ = run_agent(task)
print("\\nПроверка:", 1_250_000 * 1.15)
"""),
("md", """
Сравните ответ с проверкой. Скорее всего, маленькая модель прочитала файл, а дальше **посчитала сама, без калькулятора** — и ошиблась, хотя её прямо просили позвать калькулятор. Это ровно те ошибки из урока 17.1: неверный выбор инструмента и уверенный тон. Цикл и харнесс работают безупречно, подвела модель.

Что можно попробовать:

1. Поменяйте `MODEL` на `"Qwen/Qwen2.5-1.5B-Instruct"` и перезапустите ноутбук. Модель втрое больше; посмотрите, позовёт ли она калькулятор.
2. Передайте в `run_agent` системный промпт, например `system="Любые вычисления делай только инструментом calculator."` Помогает ли правило, сказанное словами?
3. Сломайте инструмент: попросите прочитать файл `budget.txt`, которого нет. Что модель сделает с сообщением об ошибке?
4. Посмотрите на числа «модель прочитала N токенов». Сложите их — это и есть «треугольник» из урока 1.2: каждый шаг заново читает всё, что было до него.
"""),
]

nb = build(PATH, cells)
for c in nb.cells:                         # «Наш вариант» сворачивается в Colab
    if c.cell_type == "code" and c.source.startswith("# @title"):
        c.metadata["cellView"] = "form"
nbformat.write(nb, PATH)
if "--run" in sys.argv:
    nb = execute(PATH, timeout=1800, cwd=os.path.dirname(os.path.abspath(PATH)))
    for i, text in outputs(nb):
        print(f"[cell {i}]\n{text}")
