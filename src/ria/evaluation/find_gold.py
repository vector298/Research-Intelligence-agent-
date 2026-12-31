"""Find the right papers for a multi-hop question without asking the graph.

python -m ria.evaluation.find_gold --cites 2401.15884 --text "PopQA"
python -m ria.evaluation.find_gold --authors-of 2004.04906
"""
import argparse, re
from ria.config import PROCESSED
from ria.store import load_chunks, load_papers

TESTS = re.compile(r"experiment|evaluat|result|setup|dataset|benchmark", re.I)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cites", help="keep papers that cite this arXiv ID")
    ap.add_argument("--authors-of", help="keep papers that share an author with this arXiv ID")
    ap.add_argument("--author", help="keep papers by this author")
    ap.add_argument("--text", help="keep papers whose text has these words, and show the best place")
    a = ap.parse_args()
    papers = {p.arxiv_id: p for p in load_papers()}
    print(f"\n### {vars(a)}")
    for pid in (a.cites, a.authors_of):
        if pid and pid not in papers:
            print(f"{pid} is not in the corpus")
            return
    keep = dict(papers)
    if a.cites:
        target = set(papers[a.cites].openalex_ids)
        keep = {i: p for i, p in keep.items() if target & set(p.references)}
    if a.authors_of:
        team = set(papers[a.authors_of].authors)
        keep = {i: p for i, p in keep.items() if team & set(p.authors) and i != a.authors_of}
    if a.author:
        keep = {i: p for i, p in keep.items() if a.author in p.authors}
    places: dict[str, list[tuple[bool, str]]] = {}
    if a.text:
        words = re.compile(r"(?<!\w)" + re.escape(a.text) + r"(?!\w)", re.I)
        for c in load_chunks():
            m = words.search(c["text"]) if c["arxiv_id"] in keep else None
            if m:
                line = c["text"][max(0, m.start() - 80):m.end() + 80].replace("\n", " ")
                places.setdefault(c["arxiv_id"], []).append(
                    (bool(TESTS.search(c["section"])), f"[{c['section'][:30]}] ...{line}..."))
        keep = {i: p for i, p in keep.items() if i in places}
    for i, p in sorted(keep.items(), key=lambda x: -len(places.get(x[0], []))):
        read = "in graph" if (PROCESSED / "entities" / f"{i}.json").exists() else "not read"
        print(f"{i} | {read} | {p.title[:70]}")
        if i in places:
            best = max(places[i], key=lambda x: x[0])[1]       # prefer an experiment section
            print(f"    {len(places[i])} passages: {best}")
    print(f"{len(keep)} papers")

if __name__ == "__main__":
    main()