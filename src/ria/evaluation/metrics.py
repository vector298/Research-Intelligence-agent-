def papers_in_order(hits: list[dict]) -> list[str]:
    """Several chunks can come from one paper. Count each paper once, at its best rank."""
    return list(dict.fromkeys(h["arxiv_id"] for h in hits))

def recall_at(k: int, hits: list[dict], gold: list[str]) -> float:
    found = {h["arxiv_id"] for h in hits[:k]}
    return len(found & set(gold)) / len(gold)

def reciprocal_rank(hits: list[dict], gold: list[str]) -> float:
    for rank, pid in enumerate(papers_in_order(hits), 1):
        if pid in gold:
            return 1 / rank
    return 0.0
