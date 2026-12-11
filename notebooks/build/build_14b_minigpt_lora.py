import os
import sys
from nbutil import build, execute, outputs

PATH = "../14b-minigpt-lora.ipynb"
cells = [
("md", """
# Ваша мини-GPT, этап 5: дообучаем на сказках с LoRA

Ноутбук к уроку 15.5 курса «LLM без магии». Завершаем сквозной проект. Ваша мини-GPT знает только «Онегина». Научим её писать как в сказках Пушкина — «Три девицы под окном пряли поздно вечерком» — но не трогая ни одного её веса: обучать будем только маленькие добавки LoRA.

**Где запускать.** Видеокарта не нужна: на процессоре дообучение занимает пару минут.
"""),
("code", """
import math, os, urllib.request
import torch
import torch.nn as nn

BASE = "https://kmsint.github.io/llm-course-materials"
if not os.path.exists("minigpt.py"):
    urllib.request.urlretrieve(f"{BASE}/minigpt/minigpt.py", "minigpt.py")
import minigpt

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = minigpt.Tokenizer()
_, onegin_test = minigpt.onegin_split(tok)
# Если вы загрузили свой файл minigpt-stage9.pt из раздела 10 — возьмётся он. Иначе скачается наш.
model, cfg = minigpt.load("minigpt-stage9.pt", device=device)

# Пять сказок Пушкина (о попе и Балде, о царе Салтане, о рыбаке и рыбке, о мёртвой царевне,
# о золотом петушке). Последнюю, про золотого петушка, отложим для проверки.
tales = minigpt.load_text("pushkin_tales")
split = tales.index("негде, в тридевятом царстве")
tales_train = torch.tensor(tok.encode(tales[:split]))
tales_test = torch.tensor(tok.encode(tales[split:]))
print(f"Сказки: обучение {len(tales_train):,} символов, проверка {len(tales_test):,}")
"""),
("md", """
## 1. До дообучения

Сначала посмотрим, как модель с «Онегина» справляется со сказкой, которую никогда не видела.
"""),
("code", """
def report(title):
    print(f"{title}: perplexity на «Золотом петушке» {minigpt.perplexity(model, tales_test):.2f}, "
          f"на 8-й главе «Онегина» {minigpt.perplexity(model, onegin_test):.2f}")

report("До дообучения")
print(minigpt.generate(model, tok, "три девицы под окном\\n", n=250, seed=0))
"""),
("md", """
## 2. LoRA своими руками

Как в уроке 15.5: рядом с замороженной матрицей $W$ ставим две маленькие $A$ (размер $r \\times d_{in}$) и $B$ ($d_{out} \\times r$). Выход слоя — $Wx + \\frac{\\alpha}{r} B A x$. Матрица $B$ в начале нулевая, поэтому сразу после установки модель работает в точности как раньше.
"""),
("code", """
class LoRA(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


for p in model.parameters():          # замораживаем всю модель
    p.requires_grad = False

r = 4
torch.manual_seed(0)                  # начальные A случайные — фиксируем зерно, чтобы цифры повторялись
for block in model.blocks:            # LoRA на все матрицы внимания и FFN
    block.attn.qkv = LoRA(block.attn.qkv, r)
    block.attn.proj = LoRA(block.attn.proj, r)
    block.ffn.gate = LoRA(block.ffn.gate, r)
    block.ffn.up = LoRA(block.ffn.up, r)
    block.ffn.down = LoRA(block.ffn.down, r)

trainable = minigpt.n_params(model, trainable_only=True)
total = minigpt.n_params(model)
print(f"Обучаемых параметров: {trainable:,} из {total:,} ({100 * trainable / total:.1f}%)")
report("После установки LoRA (B = 0)")
"""),
("md", """
**Задание к уроку.** Откуда взялось число обучаемых параметров? У одной добавки LoRA их $r \\cdot (d_{in} + d_{out})$. Размеры матриц: `qkv` — 96 → 288, `proj` — 96 → 96, `gate` и `up` — 96 → 256, `down` — 256 → 96, и так в каждом из трёх блоков.

## 3. Дообучение
"""),
("code", """
steps = 300   # дольше не нужно: на «Петушке» модель лучше не становится, а «Онегина» забывает сильнее
history = minigpt.train(model, tales_train, steps, cfg, test=tales_test)
report("После дообучения")
"""),
("md", """
## 4. Что изменилось
"""),
("code", """
print(minigpt.generate(model, tok, "три девицы под окном\\n", n=250, seed=0))
"""),
("md", """
Сравните с текстом до дообучения. Пушкиным модель не стала — она маленькая, а сказок у неё всего 48 тысяч символов. Но в тексте проскакивают сказочные слова и обороты, а главное видно по цифрам: perplexity на «Золотом петушке», которого модель при дообучении не видела, заметно упала. Модель выучила язык сказок, а не конкретный текст.

Цена — забывчивость: на «Онегине» модель стала хуже. Старые веса мы не трогали, но добавки LoRA работают всегда и тянут в сторону сказок. Поэтому на практике такие добавки хранят отдельно и подключают по необходимости: одна базовая модель, много маленьких «насадок», каждая весит доли процента от модели.

## 5. Попробуйте сами

- Поставьте `r = 1` и `r = 16`. Как меняется число параметров и качество на «Петушке»?
- Поставьте LoRA только на `qkv` и `proj`. Хватит ли одних матриц внимания, чтобы выучить стиль?
- Сравните с полным дообучением: загрузите свежую модель, ничего не замораживайте и обучите те же 300 шагов. Какая модель лучше на «Петушке»? Какая сильнее забыла «Онегина»? Почему так может быть, если у полного дообучения в 17 раз больше обучаемых параметров?
"""),
]
build(PATH, cells, colab_gpu=False)
if "--run" in sys.argv:
    nb = execute(PATH, timeout=1800, cwd=os.environ.get("NB_RUN_DIR", "."))
    for i, t in outputs(nb):
        print(f"[{i}]", t[:3000])
