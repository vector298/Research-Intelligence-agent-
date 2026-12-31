"""python -m ria.graph.load"""
import json
from ria.config import ROOT
from ria.graph.extract import FOLDER, Entities, Method
from ria.graph.neo import run
from ria.graph.normalise import build_map, learn_short_forms
from ria.store import load_chunks, load_papers

KEYS = {"Paper": "arxiv_id", "Author": "name", "Method": "name", "Dataset": "name",
        "Topic": "name", "Venue": "name"}

def link(rows: list[dict], label: str, rel: str) -> None:
    """(:Paper)-[:rel]->(:label). Labels and types come from our code, never from user text."""
    run(f"UNWIND $rows AS r MATCH (p:Paper {{arxiv_id: r.pid}}) "
        f"MERGE (n:{label} {{name: r.name}}) MERGE (p)-[:{rel}]->(n)", rows=rows)
def read_entities() -> dict[str, Entities]:
    """What the LLM found, with our hand corrections on top."""
    found = {f.stem: Entities.model_validate_json(f.read_text(encoding="utf-8")) for f in FOLDER.glob("*.json")}
    fixes = json.loads((ROOT / "config/corrections.json").read_text(encoding="utf-8"))
    for pid, changes in fixes.items():
        if pid in found:
            roles = {m.name: m.role for m in found[pid].methods} | changes
            found[pid].methods = [Method(name=n, role=r) for n, r in roles.items() if r]
    return found
def main():
    papers = load_papers()
    run("MATCH (n) DETACH DELETE n")                     # rebuild from files every time
    for label, k in KEYS.items():
        run(f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.{k} IS UNIQUE")

    run("UNWIND $rows AS r MERGE (p:Paper {arxiv_id: r.arxiv_id}) SET p.title = r.title, p.year = r.year",
        rows=[p.model_dump(include={"arxiv_id", "title", "year"}) for p in papers])
    run("UNWIND $rows AS r MATCH (p:Paper {arxiv_id: r.pid}) MERGE (a:Author {name: r.name}) "
        "MERGE (a)-[:AUTHOR]->(p)", rows=[{"pid": p.arxiv_id, "name": a} for p in papers for a in p.authors])
    link([{"pid": p.arxiv_id, "name": t} for p in papers for t in p.topics], "Topic", "HAS_TOPIC")
    link([{"pid": p.arxiv_id, "name": p.venue} for p in papers if p.venue], "Venue", "PUBLISHED_IN")

    owner = {o: p.arxiv_id for p in papers for o in p.openalex_ids}
    run("UNWIND $rows AS r MATCH (a:Paper {arxiv_id: r.a}), (b:Paper {arxiv_id: r.b}) MERGE (a)-[:CITES]->(b)",
        rows=[{"a": p.arxiv_id, "b": owner[r]} for p in papers for r in p.references
              if r in owner and owner[r] != p.arxiv_id])

    found = read_entities()
    learnt = learn_short_forms([c["text"] for c in load_chunks()])
    methods = build_map([m.name for e in found.values() for m in e.methods], learnt)
    datasets = build_map([d for e in found.values() for d in e.datasets], learnt)
    for role in ("PROPOSES", "EXTENDS", "USES"):
        link([{"pid": pid, "name": methods[m.name]} for pid, e in found.items()
              for m in e.methods if m.role == role], "Method", role)
    link([{"pid": pid, "name": datasets[d]} for pid, e in found.items() for d in e.datasets],
         "Dataset", "EVALUATES")

    for r in run("MATCH (n) RETURN labels(n)[0] AS kind, count(*) AS n ORDER BY n DESC") + \
             run("MATCH ()-[r]->() RETURN type(r) AS kind, count(*) AS n ORDER BY n DESC"):
        print(f"{r['kind']:<14}{r['n']}")

if __name__ == "__main__":
    main()