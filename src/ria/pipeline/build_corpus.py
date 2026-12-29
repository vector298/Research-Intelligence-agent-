"""python -m ria.pipeline.build_corpus --limit 700"""
import argparse, json
from collections import Counter
from ria.collectors import arxiv, openalex
from ria.config import CORPUS, ROOT
from ria.processing.clean import dedupe, validate

PHRASES = ["retrieval-augmented generation", "dense retrieval", "open-domain question answering"]

def report(papers, bad, raw_count) -> str:
    ids = {i for p in papers for i in p.openalex_ids}
    inside = sum(1 for p in papers for r in p.references if r in ids)
    lines = ["# Corpus report", "",
             f"- Raw records: {raw_count}", f"- Kept: {len(papers)}", f"- Rejected: {len(bad)}",
             f"- Merged duplicates: {raw_count - len(bad) - len(papers)}",
             f"- With at least one reference: {sum(bool(p.references) for p in papers)}",
             f"- Citations that point to another paper in the corpus: {inside}", "", "## By year", ""]
    lines += [f"- {y}: {n}" for y, n in sorted(Counter(p.year for p in papers).items())]
    lines += ["", "## Why records were rejected", ""]
    lines += [f"- {w}: {n}" for w, n in Counter(b["why"][0] for b in bad).most_common(5)]
    return "\n".join(lines) + "\n"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=700)
    ap.add_argument("--years", default="2019-2026")
    a = ap.parse_args()

    works = [w for ph in PHRASES for w in openalex.search(ph, a.years, a.limit // len(PHRASES) + 1)]
    rows = [openalex.to_fields(w) for w in works]
    official = arxiv.fetch_metadata(sorted({r["arxiv_id"] for r in rows if r["arxiv_id"]}))
    for r in rows:
        r.update(official.get(r["arxiv_id"], {}))       # arXiv's title and abstract are cleaner
    good, bad = validate(rows)
    papers = sorted(dedupe(good), key=lambda p: -p.cited_by_count)

    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    CORPUS.write_text("".join(p.model_dump_json() + "\n" for p in papers), encoding="utf-8")
    (ROOT / "data/invalid/rejected.jsonl").write_text(
        "".join(json.dumps(b) + "\n" for b in bad), encoding="utf-8")
    text = report(papers, bad, len(rows))
    (ROOT / "docs/corpus_report.md").write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    main()