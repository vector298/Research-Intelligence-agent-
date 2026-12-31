"""python -m ria.graph.check   (prints what to review by hand)"""
from ria.graph.load import read_entities
from ria.graph.neo import run
from ria.store import load_papers

def main():
    found = read_entities()
    empty = [pid for pid, e in found.items() if not any(m.role == "PROPOSES" for m in e.methods)]
    print(f"{len(found)} papers read, {len(empty)} propose nothing")

    print("\nWho proposes DPR, and how many papers cite each one:")
    for r in run("MATCH (:Method {name: 'DPR'})<-[:PROPOSES]-(p:Paper) OPTIONAL MATCH (p)<-[:CITES]-(c:Paper) "
                 "RETURN p.arxiv_id AS id, p.title AS title, count(c) AS cited"):
        print(f"  {r['id']}  {r['title'][:60]}  cited by {r['cited']}")

    print("\nMethods proposed by more than one paper:")
    for r in run("MATCH (p:Paper)-[:PROPOSES]->(m:Method) WITH m, collect(p.arxiv_id) AS ids "
                 "WHERE size(ids) > 1 RETURN m.name AS name, ids ORDER BY size(ids) DESC, name LIMIT 30"):
        print(f"  {r['name']}: {', '.join(r['ids'][:6])}")

    print("\nTop 50 datasets:")
    rows = run("MATCH (d:Dataset)<-[:EVALUATES]-(p:Paper) RETURN d.name AS name, count(p) AS n "
               "ORDER BY n DESC, name LIMIT 50")
    print("  " + ", ".join(f"{r['name']} ({r['n']})" for r in rows))

    titles = {p.arxiv_id: p.title for p in load_papers()}
    print("\nPropose nothing:")
    for pid in empty:
        names = ", ".join(f"{m.name}={m.role}" for m in found[pid].methods[:8])
        print(f"  {pid} | {titles[pid][:70]} | {names}")

if __name__ == "__main__":
    main()