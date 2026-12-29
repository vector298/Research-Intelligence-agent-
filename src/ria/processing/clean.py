import re
from pydantic import ValidationError
from ria.schema.paper import Paper

def title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())

def keys(p: Paper) -> list[str]:
    ks = [f"arxiv:{p.arxiv_id}", f"title:{title_key(p.title)}"]
    return ks + ([f"doi:{p.doi}"] if p.doi else [])

def merge(a: Paper, b: Paper) -> Paper:
    """Keep the record with more references, then fill its gaps from the other one."""
    best, other = (a, b) if len(a.references) >= len(b.references) else (b, a)
    return best.model_copy(update={
        "openalex_ids": sorted(set(a.openalex_ids + b.openalex_ids)),
        "references": sorted(set(a.references + b.references)),
        "doi": best.doi or other.doi,
        "venue": best.venue or other.venue,
        "topics": best.topics or other.topics,
        "cited_by_count": max(a.cited_by_count, b.cited_by_count),
    })

def validate(rows: list[dict]) -> tuple[list[Paper], list[dict]]:
    good, bad = [], []
    for row in rows:
        try:
            good.append(Paper(**row))
        except ValidationError as e:
            bad.append({"row": row, "why": [f"{x['loc'][0]}: {x['msg']}" for x in e.errors()]})
    return good, bad

def dedupe(papers: list[Paper]) -> list[Paper]:
    kept: list[Paper] = []
    where: dict[str, int] = {}              # key -> position in kept
    for p in papers:
        hit = next((where[k] for k in keys(p) if k in where), None)
        if hit is None:
            hit = len(kept)
            kept.append(p)
        else:
            kept[hit] = merge(kept[hit], p)
        for k in keys(p):
            where.setdefault(k, hit)
    return kept