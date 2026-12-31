import argparse, json, time
from statistics import mean
from ria.config import ROOT
from ria.evaluation.metrics import papers_in_order, recall_at, reciprocal_rank
from ria.graph.graphrag import graph_facts, graph_search
from ria.retrieval.search import SYSTEMS

def graphrag(question: str, k: int = 10) -> list[dict]:
    """GraphRAG search that also shows which pattern Qwen picked."""
    pattern, rows = graph_facts(question)
    if k > 1:                                       # stay quiet during the warm-up
        print(f"[{pattern}, {len(rows)} facts] {question}")
    return graph_search(question, k, facts=rows)

SYSTEMS = SYSTEMS | {"graphrag": graphrag}

def load_questions(file: str) -> list[dict]:
    rows = [json.loads(l) for l in (ROOT / "eval" / file).read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = sum(not r.get("reviewed") for r in rows)
    if todo:
        print(f"WARNING: {todo} of {len(rows)} questions are not reviewed yet\n")
    return rows

def evaluate(search, questions: list[dict], misses: bool = False) -> dict:
    r5, rr, ms = [], [], []
    for q in questions:
        start = time.perf_counter()
        hits = search(q["question"], 10)
        ms.append(1000 * (time.perf_counter() - start))
        r5.append(recall_at(5, hits, q["papers"]))
        rr.append(reciprocal_rank(hits, q["papers"]))
        if misses and r5[-1] < 1:
            print(f"MISS {r5[-1]:.1f}  {q['question']}\n   want {q['papers']}  got {papers_in_order(hits[:5])}")
    return {"Recall@5": mean(r5), "MRR@10": mean(rr), "ms": sorted(ms)[len(ms) // 2]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=["dense"])
    ap.add_argument("--file", default="questions.jsonl")
    ap.add_argument("--misses", action="store_true")
    a = ap.parse_args()
    questions = load_questions(a.file)
    out = [f"{len(questions)} questions from {a.file}", "",
           "| System | Recall@5 | MRR@10 | Median ms |", "| --- | --- | --- | --- |"]
    for n in a.systems:
        print(f"\n--- {n} ---")
        SYSTEMS[n]("warm up", 1)
        m = evaluate(SYSTEMS[n], questions, a.misses)
        out.append(f"| {n} | {m['Recall@5']:.3f} | {m['MRR@10']:.3f} | {m['ms']:.0f} |")
    text = "\n".join(out)
    (ROOT / "eval" / a.file.replace(".jsonl", "_results.md")).write_text(text + "\n", encoding="utf-8")
    print("\n" + text)

if __name__ == "__main__":
    main()