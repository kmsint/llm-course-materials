"""Build data/pushkin_tales.txt from Russian Wikisource.

Five verse tales by A. S. Pushkin, edition «ПСС в 10 т., 1977—1979, т. 4» (the same edition family as
onegin.txt). Public domain (PD-old). Run: python3 build_tales.py  (writes pushkin_tales.txt next to it).
"""
import json
import os
import time
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

TITLES = [
    "Сказка о попе и о работнике его Балде (Пушкин)",
    "Сказка о царе Салтане (Пушкин)",
    "Сказка о рыбаке и рыбке (Пушкин)",
    "Сказка о мёртвой царевне и о семи богатырях (Пушкин)",
    "Сказка о золотом петушке (Пушкин)",
]
API = "https://ru.wikisource.org/w/api.php"


def wikitext(title):
    cache = os.environ.get("WIKI_CACHE")
    if cache:
        p = Path(cache) / (title.split(" (")[0].replace(" ", "_") + ".wiki")
        if p.exists():
            return p.read_text(encoding="utf-8")
    time.sleep(1)   # Wikisource rate-limits bursts (HTTP 429)
    q = urllib.parse.urlencode({"action": "parse", "page": title, "prop": "wikitext", "format": "json", "redirects": 1})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "llm-course-materials/1.0"})
    return json.load(urllib.request.urlopen(req))["parse"]["wikitext"]["*"]


def body(w):
    lines = w.splitlines()
    # the poem starts on the line after the {{F1|title|  /  {{poemx|title|... header
    start = next(i for i, l in enumerate(lines) if l.startswith(("{{F1|", "{{poemx|"))) + 1
    # and ends at the date line "|1831}}" / "|14 октября 1833}}" closing the template
    end = next(i for i in range(start, len(lines)) if re.match(r"^\|\s*\d", lines[i]))
    return lines[start:end]


def clean(lines):
    out = []
    for l in lines:
        l = re.sub(r"<ref>.*?</ref>", "", l)
        l = re.sub(r"\{\{[RI]float\|[^}]*\}\}", "", l)
        l = re.sub(r"\{\{indent\|\d+\|(.*?)\}\}", r"\1", l)
        l = re.sub(r"\{\{indent\|\d+\}\}", "", l)
        l = l.replace("''", "")
        l = re.sub(r"<[^>]+>", "", l)
        l = l.replace("&nbsp;", " ").replace("\xa0", " ")
        # drop combining stress marks and invisible characters, as in onegin.txt
        l = "".join(c for c in unicodedata.normalize("NFC", l) if unicodedata.category(c) not in ("Mn", "Cf"))
        out.append(l.lstrip(":").rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    assert "{{" not in text and "[[" not in text and "|" not in text, "leftover markup"
    return text


def main():
    parts = [clean(body(wikitext(t))) for t in TITLES]
    text = "\n\n".join(parts) + "\n"
    Path(__file__).with_name("pushkin_tales.txt").write_text(text, encoding="utf-8")
    print(f"{len(text):,} characters, {len(set(text.lower()))} distinct after lowercasing")


if __name__ == "__main__":
    main()
