from functools import lru_cache
import torch
from sentence_transformers import SentenceTransformer
from ria.config import EMBED_MODEL

@lru_cache(maxsize=1)
def model() -> SentenceTransformer:
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(EMBED_MODEL, device=device)

def passage_text(chunk: dict) -> str:
    """The title and section travel with the chunk, so 'our method' has a subject."""
    return f"{chunk['title']}. {chunk['section']}. {chunk['text']}"

def embed(texts: list[str], progress: bool = False) -> list[list[float]]:
    return model().encode(texts, batch_size=64, normalize_embeddings=True,
                          show_progress_bar=progress).tolist()