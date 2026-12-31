"""Give every method and dataset one name, so the graph gets one node for each."""
import json, re
from collections import Counter
from rapidfuzz import fuzz
from ria.config import ROOT
from ria.graph.extract import squash

ALIASES: dict[str, str] = json.loads((ROOT / "config/aliases.json").read_text(encoding="utf-8"))
SUFFIX = re.compile(r" (models?|datasets?|corpus|benchmarks?|algorithm|retriever)$")
SHORT_FORM = re.compile(r"((?:[\w-]+ ){1,8})\(([A-Z][A-Za-z0-9-]{1,9})\)")

def key(name: str) -> str:
    return SUFFIX.sub("", squash(name))

def spells(words: list[str], short: str) -> bool:
    """Do the first letters of the words contain the capitals of the short form, in order?"""
    initials = iter(w[0].lower() for w in re.split(r"[ -]", " ".join(words)) if w)
    return words[0][0].lower() == short[0].lower() and all(c.lower() in initials for c in short if c.isupper())

def learn_short_forms(texts: list[str]) -> dict[str, str]:
    """Papers define their own aliases: 'Fusion-in-Decoder (FiD)' -> {'fusion in decoder': 'FiD'}."""
    votes: dict[str, Counter] = {}
    for t in texts:
        for before, short in SHORT_FORM.findall(t):
            words = before.split()
            if sum(c.isupper() for c in short) < 2:
                continue
            for n in range(1, len(words) + 1):           
                if spells(words[-n:], short):
                    votes.setdefault(key(" ".join(words[-n:])), Counter())[short] += 1
                    break
    return {k: c.most_common(1)[0][0] for k, c in votes.items()}
def drop_long_form(name: str) -> str:
    """'Dense Passage Retriever (DPR)' -> 'DPR'. Other brackets are left alone."""
    m = SHORT_FORM.fullmatch(name)
    return m[2] if m and spells(m[1].split(), m[2]) else name
def same(a: str, b: str) -> bool:
    """Small spelling differences only. 'GPT 3' and 'GPT 4' must stay apart."""
    if re.findall(r"\d+", a) != re.findall(r"\d+", b) or min(len(a), len(b)) < 6:
        return False
    return a.replace(" ", "") == b.replace(" ", "") or fuzz.ratio(a, b) >= 92

def build_map(names: list[str], learnt: dict[str, str] | None = None) -> dict[str, str]:
    """Map every raw name to the one display name of its group."""
    learnt = learnt or {}
    def expand(n):                                      
        n = drop_long_form(n)
        n = learnt.get(key(n), n)
        return ALIASES.get(key(n), n)
    def group(n):
        k = key(expand(n))
        return next((d for d in display if d == k or same(d, k)), k)
    display: dict[str, str] = {}
    for n, _ in Counter(map(expand, names)).most_common():   
        display.setdefault(group(n), n)
    return {n: display[group(n)] for n in set(names)}