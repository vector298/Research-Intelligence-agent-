"""python -m ria.evaluation.make_questions --n 35   (then review every line by hand)"""
import argparse, json, random
from pydantic import BaseModel
from ria.config import ROOT
from ria.llm import chat
from ria.store import load_chunks

FILE = ROOT / "eval" / "questions.jsonl"
SYSTEM = """You write test questions for a search system over research papers.
Write one question that the passage answers and that a student might really ask.
Do not copy phrases from the passage. Do not say "this paper", "the passage" or "the authors".
The question must make sense to someone who has not seen the passage.
Then give the answer in one sentence, using only the passage."""

class Draft(BaseModel):
    question: str
    answer: str

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=35)
    a = ap.parse_args()
    by_paper: dict[str, list[dict]] = {}
    for c in load_chunks():
        if len(c["text"].split()) >= 35:
            by_paper.setdefault(c["arxiv_id"], []).append(c)
    rng = random.Random(7)                              # fixed seed: same papers every time
    papers = rng.sample(sorted(by_paper), min(a.n, len(by_paper)))
    FILE.parent.mkdir(exist_ok=True)
    with FILE.open("a", encoding="utf-8") as out:       # appends, so your own questions stay
        for pid in papers:
            c = rng.choice(by_paper[pid])
            d = chat(SYSTEM, f"Title: {c['title']}\nPassage: {c['text']}", schema=Draft)
            out.write(json.dumps({"question": d.question, "papers": [pid], "answer": d.answer,
                                  "source": "llm", "reviewed": False}) + "\n")
            print("-", d.question)

if __name__ == "__main__":
    main()