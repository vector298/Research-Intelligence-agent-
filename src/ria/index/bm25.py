"""BM25 as sparse vectors. We compute the term weights, Qdrant multiplies in the IDF."""
import re, zlib
from collections import Counter
from qdrant_client import models
from ria.index.embed import passage_text
from ria.index.qdrant import NAME, client, only, point_id

K1, B = 1.2, 0.75
STOP = set("a an and are as at be by can do does for from how in into is it its of on or that the "
           "their this to was we were what when which who why will with".split())

def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def word_id(word: str) -> int:
    return zlib.crc32(word.encode())        # Python's own hash() changes on every run

def doc_vector(text: str, average_length: float) -> models.SparseVector:
    counts = Counter(tokens(text))
    norm = K1 * (1 - B + B * sum(counts.values()) / average_length)
    weights = {word_id(w): tf * (K1 + 1) / (tf + norm) for w, tf in counts.items()}
    return models.SparseVector(indices=list(weights), values=list(weights.values()))

def query_vector(text: str) -> models.SparseVector:
    ids = sorted({word_id(w) for w in tokens(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))

def add_to_index(chunks: list[dict]) -> None:
    texts = [passage_text(c) for c in chunks]
    average = sum(len(tokens(t)) for t in texts) / len(texts)
    for i in range(0, len(chunks), 256):
        client().update_vectors(NAME, points=[
            models.PointVectors(id=point_id(c["chunk_id"]), vector={"bm25": doc_vector(t, average)})
            for c, t in zip(chunks[i:i + 256], texts[i:i + 256])])

def bm25_search(question: str, k: int = 10, arxiv_ids: list[str] | None = None) -> list[dict]:
    hits = client().query_points(NAME, query=query_vector(question), using="bm25", limit=k,
                                 query_filter=only(arxiv_ids)).points
    return [h.payload | {"score": h.score} for h in hits]