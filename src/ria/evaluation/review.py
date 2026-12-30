"""python -m ria.evaluation.review   (y = keep, n = delete, q = stop and carry on later)"""
import json
from ria.evaluation.make_questions import FILE
from ria.store import load_chunks

DELETE = {1, 3, 4, 6, 14, 18, 23, 27, 28, 34}
REWORD = {
    2: "Why can a question answering model look well calibrated but still not help users tell right answers from wrong ones?",
    8: "How does typos-aware training help BERT retrievers and re-rankers cope with misspelled queries?",
    15: "How can you search for similar legal cases when each case is too long for a language model's input?",
    22: "How can a single poisoned document attack a RAG system only when a trigger word appears in the query?",
    24: "How does VideoRAG compare with other RAG systems and long video understanding methods?",
}

def save(rows: list[dict]):
    FILE.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

def main():
    rows = [json.loads(line) for line in FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) == 35 and not any(r["reviewed"] for r in rows):    # first run only
        for n, text in REWORD.items():
            rows[n - 1]["question"] = text
        rows = [r for n, r in enumerate(rows, 1) if n not in DELETE]
        save(rows)
    titles = {c["arxiv_id"]: c["title"] for c in load_chunks()}
    for r in [r for r in rows if not r["reviewed"]]:
        print(f"\nQ: {r['question']}\nA: {r.get('answer', '')}")
        for p in r["papers"]:
            print(f"   {titles.get(p, 'NOT IN CORPUS')}  https://arxiv.org/abs/{p}")
        key = ""
        while key not in ("y", "n", "q"):
            key = input("keep? y/n/q: ").strip().lower()
        if key == "q":
            break
        if key == "y":
            r["reviewed"] = True
        else:
            rows.remove(r)
        save(rows)
    print(f"\n{sum(r['reviewed'] for r in rows)} reviewed, {sum(not r['reviewed'] for r in rows)} left")

if __name__ == "__main__":
    main()