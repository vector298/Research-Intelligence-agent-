"""python -m ria.graph.graphrag "Which methods come from papers that cite the DPR paper?" """
import sys
from functools import lru_cache
from typing import Literal
from pydantic import create_model
from ria.graph.extract import squash
from ria.graph.neo import run
from ria.graph.normalise import ALIASES, key
from ria.llm import chat
from ria.rag.answer import answer
from ria.retrieval.search import rerank, hybrid_search, reranked_search

# name: (what it answers, entities it needs, Cypher returning fact + papers)
TEMPLATES = {
    "builds_on": (
        "methods proposed by papers that cite the paper which proposed a given method", ["Method"], """
        MATCH (:Method {name: $Method[0]})<-[:PROPOSES]-(p0:Paper)<-[:CITES]-(p:Paper)-[:PROPOSES]->(m:Method)
        WHERE m.name <> $Method[0]
        RETURN m.name + ' is proposed by "' + p.title + '", which cites the ' + $Method[0] + ' paper' AS fact,
               [p.arxiv_id] AS papers"""),
    "cites_and_evaluates": (
        "papers that cite a given method's paper and evaluate on a given dataset", ["Method", "Dataset"], """
        MATCH (:Method {name: $Method[0]})<-[:PROPOSES]-(p0:Paper)<-[:CITES]-(p:Paper)
              -[:EVALUATES]->(:Dataset {name: $Dataset[0]})
        RETURN '"' + p.title + '" cites the ' + $Method[0] + ' paper and evaluates on ' + $Dataset[0] AS fact,
               [p.arxiv_id] AS papers"""),
    "same_authors": (
        "other methods proposed by the authors of a given method", ["Method"], """
        MATCH (:Method {name: $Method[0]})<-[:PROPOSES]-(p0:Paper)<-[:AUTHOR]-(a:Author)
              -[:AUTHOR]->(p:Paper)-[:PROPOSES]->(m:Method)
        WHERE p <> p0
        RETURN a.name + ' worked on ' + $Method[0] + ' and also on ' + m.name AS fact, [p.arxiv_id] AS papers"""),
    "shared_datasets": (
        "datasets that two given methods were both evaluated on", ["Method", "Method"], """
        MATCH (:Method {name: $Method[0]})<-[:PROPOSES]-(p1:Paper)-[:EVALUATES]->(d:Dataset)
              <-[:EVALUATES]-(p2:Paper)-[:PROPOSES]->(:Method {name: $Method[1]})
        RETURN $Method[0] + ' and ' + $Method[1] + ' are both evaluated on ' + d.name AS fact,
               [p1.arxiv_id, p2.arxiv_id] AS papers"""),
    "author_datasets": (
        "datasets used in the papers of a given author", ["Author"], """
        MATCH (:Author {name: $Author[0]})-[:AUTHOR]->(p:Paper)-[:EVALUATES]->(d:Dataset)
        RETURN $Author[0] + ' evaluated on ' + d.name + ' in "' + p.title + '"' AS fact, [p.arxiv_id] AS papers"""),
    "dataset_papers": (
        "papers and methods evaluated on a given dataset", ["Dataset"], """
        MATCH (:Dataset {name: $Dataset[0]})<-[:EVALUATES]-(p:Paper)
        OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
        RETURN '"' + p.title + '" evaluates ' + coalesce(m.name, 'its method') + ' on ' + $Dataset[0] AS fact,
               [p.arxiv_id] AS papers"""),
}

@lru_cache(maxsize=1)
def names() -> list[tuple[str, str]]:
    rows = run("MATCH (n) WHERE n:Method OR n:Dataset OR n:Author RETURN labels(n)[0] AS kind, n.name AS name")
    return sorted(((r["kind"], r["name"]) for r in rows), key=lambda r: -len(r[1]))

def link_entities(question: str) -> dict[str, list[str]]:
    """Find graph names inside the question, longest first, so 'BERT-large' beats 'BERT'."""
    text = f" {squash(question)} "
    for alias, name in ALIASES.items():
        text = text.replace(f" {alias} ", f" {squash(name)} ")
    found = []
    for kind, name in names():
        k = f" {key(name)} "
        if len(k) > 3 and k in text:
            found.append((text.index(k), kind, name))
            text = text.replace(k, " " + "_" * (len(k) - 2) + " ")     # used up
    out: dict[str, list[str]] = {}
    for _, kind, name in sorted(found):                                 # in the order they were asked
        out.setdefault(kind, []).append(name)
    return out

def possible(found: dict[str, list[str]]) -> list[str]:
    return [t for t, (_, needs, _) in TEMPLATES.items()
            if all(len(found.get(kind, [])) >= needs.count(kind) for kind in needs)]

def choose(question: str, options: list[str]) -> str | None:
    if not options:
        return None
    Choice = create_model("Choice", pattern=(Literal[tuple(options + ["none"])], ...))
    menu = "\n".join(f"{o}: {TEMPLATES[o][0]}" for o in options) + "\nnone: no pattern fits"
    c = chat("Pick the graph pattern that answers the question.", f"Patterns:\n{menu}\n\nQuestion: {question}",
             schema=Choice, max_tokens=50)
    return None if c.pattern == "none" else c.pattern

def graph_facts(question: str) -> tuple[str | None, list[dict]]:
    found = link_entities(question)
    pattern = choose(question, possible(found))
    if not pattern:
        return None, []
    rows = run(TEMPLATES[pattern][2], **{k: found.get(k, []) for k in ("Method", "Dataset", "Author")})
    return pattern, rows

def graph_search(question: str, k: int = 10, facts: list[dict] | None = None) -> list[dict]:
    """Graph picks the papers, vector + BM25 + reranker pick the best passage from each one."""
    rows = graph_facts(question)[1] if facts is None else facts
    ids = list(dict.fromkeys(pid for r in rows for pid in r["papers"]))
    if not ids:
        return reranked_search(question, k)                             # fall back to Module 3
    best: dict[str, dict] = {}
    for h in rerank(question, hybrid_search(question, 50, ids), 50):
        best.setdefault(h["arxiv_id"], h)
    return list(best.values())[:k]

def ask(question: str, k: int = 5) -> dict:
    pattern, rows = graph_facts(question)
    def search(q, n):
        hits = graph_search(q, n, facts=rows)
        if not rows:
            return hits
        note = "\n".join(dict.fromkeys(r["fact"] for r in rows[:20]))
        return [{"arxiv_id": "graph", "title": "Knowledge graph", "year": "from the corpus",
                 "section": pattern, "text": note}] + hits
    return answer(question, search, k) | {"pattern": pattern, "facts": len(rows)}

if __name__ == "__main__":
    r = ask(sys.argv[1])
    print(f"pattern: {r['pattern']}, {r['facts']} facts\n\n{r['answer']}\n")
    for i, c in r["sources"].items():
        print(f"[{i}] {c['title']} ({c['year']}), {c['section']}")