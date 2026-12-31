"""python -m ria.graph.extract --limit 50   (safe to stop and restart)"""
import argparse, re, time
from typing import Literal
from pydantic import BaseModel
from ria.config import PDFS, PROCESSED
from ria.llm import chat
from ria.store import load_chunks, load_papers

FOLDER = PROCESSED / "entities"
SYSTEM = """You read part of a machine learning paper and list named things in it.
methods: named models, systems or algorithms, such as BERT or BM25. Give each one a role:
  PROPOSES: this paper introduces it as its own contribution.
  EXTENDS: this paper builds its own method on top of it.
  USES: this paper uses it as a component or a baseline.
datasets: named datasets or benchmarks the paper evaluates on, such as SQuAD.
Copy names exactly as written. Skip general phrases such as "neural network" or "language model"."""

class Method(BaseModel):
    name: str
    role: Literal["PROPOSES", "EXTENDS", "USES"]

class Entities(BaseModel):
    methods: list[Method]
    datasets: list[str]

def squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def grounded(e: Entities, text: str) -> Entities:
    """Drop every name that is not in the text. This removes invented entities."""
    page = f" {squash(text)} "
    ok = lambda name: len(squash(name)) > 1 and f" {squash(name)} " in page
    return Entities(methods=[m for m in e.methods if ok(m.name)], datasets=[d for d in e.datasets if ok(d)])

def reading_text(title: str, chunks: list[dict], max_words: int = 900) -> str:
    """Abstract first, then experiment sections (datasets live there), then the rest in order."""
    def order(c):
        s = c["section"].lower()
        return 0 if s == "abstract" else 1 if re.search(r"experiment|evaluat|result|setup", s) else 2
    text, used = title + "\n", 0
    for c in sorted(chunks, key=order):
        n = len(c["text"].split())
        if used + n > max_words:
            break
        text, used = text + c["text"] + "\n", used + n
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    chunks: dict[str, list[dict]] = {}
    for c in load_chunks():
        chunks.setdefault(c["arxiv_id"], []).append(c)
    with_pdf = [p for p in load_papers()
                if (PDFS / f"{p.arxiv_id}.pdf").exists() and p.arxiv_id in chunks][:a.limit]
    for i, p in enumerate(with_pdf, 1):
        target = FOLDER / f"{p.arxiv_id}.json"
        if target.exists():
            continue
        text = reading_text(p.title, chunks[p.arxiv_id])
        start = time.perf_counter()
        try:
            raw = chat(SYSTEM, text, schema=Entities, max_tokens=900)
        except Exception as e:
            print("skipped", p.arxiv_id, type(e).__name__)
            continue
        kept = grounded(raw, text)
        target.write_text(kept.model_dump_json(), encoding="utf-8")
        lost = len(raw.methods) + len(raw.datasets) - len(kept.methods) - len(kept.datasets)
        print(f"{i}/{len(with_pdf)} {p.title[:50]}: {len(kept.methods)} methods, "
              f"{len(kept.datasets)} datasets, {lost} dropped, {time.perf_counter() - start:.0f}s")

if __name__ == "__main__":
    main()