"""Small helpers to read the files the pipeline writes."""
import json
from ria.config import CHUNKS, CORPUS
from ria.schema.paper import Paper

def load_papers() -> list[Paper]:
    return [Paper.model_validate_json(l) for l in CORPUS.read_text(encoding="utf-8").splitlines()]

def load_chunks() -> list[dict]:
    return [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines()]