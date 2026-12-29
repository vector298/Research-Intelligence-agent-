import uuid
from functools import lru_cache
from qdrant_client import QdrantClient, models
from ria.config import QDRANT_URL
from ria.index.embed import embed, passage_text

NAME = "chunks"

@lru_cache(maxsize=1)
def client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=60)

def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))     # same chunk, same ID, every run

def rebuild(chunks: list[dict]) -> None:
    c = client()
    if c.collection_exists(NAME):
        c.delete_collection(NAME)
    c.create_collection(
        NAME,
        vectors_config={"dense": models.VectorParams(
            size=len(embed(["size check"])[0]), distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    c.create_payload_index(NAME, "arxiv_id", models.PayloadSchemaType.KEYWORD)
    vectors = embed([passage_text(x) for x in chunks], progress=True)
    c.upload_points(NAME, [models.PointStruct(id=point_id(x["chunk_id"]), vector={"dense": v}, payload=x)
                           for x, v in zip(chunks, vectors)], batch_size=256, wait=True)

def only(arxiv_ids: list[str] | None) -> models.Filter | None:
    """Restrict a search to some papers. Module 4 uses this."""
    if arxiv_ids is None:
        return None
    return models.Filter(must=[models.FieldCondition(key="arxiv_id", match=models.MatchAny(any=arxiv_ids))])

def dense_search(question: str, k: int = 10, arxiv_ids: list[str] | None = None) -> list[dict]:
    hits = client().query_points(NAME, query=embed([question])[0], using="dense", limit=k,
                                 query_filter=only(arxiv_ids)).points
    return [h.payload | {"score": h.score} for h in hits]