from functools import lru_cache
from sentence_transformers import CrossEncoder
from ria.config import RERANK_MODEL
from ria.index.bm25 import bm25_search
from ria.index.embed import passage_text
from ria.index.qdrant import dense_search

def rrf(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists."""
    scores, chunk = {}, {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, 1):
            cid = h["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
            chunk[cid] = h
    best = sorted(scores, key=scores.get, reverse=True)
    return [chunk[c] | {"score": scores[c]} for c in best]

def hybrid_search(question: str, k: int = 10, arxiv_ids=None, pool: int = 50) -> list[dict]:
    return rrf([dense_search(question, pool, arxiv_ids), bm25_search(question, pool, arxiv_ids)])[:k]

@lru_cache(maxsize=1)
def cross_encoder() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, max_length=512)

def rerank(question: str, hits: list[dict], k: int) -> list[dict]:
    if not hits:
        return []
    scores = cross_encoder().predict([(question, passage_text(h)) for h in hits])
    order = sorted(zip(scores, hits), key=lambda pair: -pair[0])
    return [h | {"score": float(s)} for s, h in order[:k]]

def reranked_search(question: str, k: int = 10, arxiv_ids=None, pool: int = 30) -> list[dict]:
    return rerank(question, hybrid_search(question, pool, arxiv_ids), k)

SYSTEMS = {"dense": dense_search, "bm25": bm25_search,
           "hybrid": hybrid_search, "hybrid+rerank": reranked_search}