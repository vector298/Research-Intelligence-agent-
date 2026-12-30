"""python -m ria.pipeline.add_bm25   (run after build_index)"""
from ria.index.bm25 import add_to_index
from ria.store import load_chunks

if __name__ == "__main__":
    chunks = load_chunks()
    add_to_index(chunks)
    print("BM25 vectors added to", len(chunks), "chunks")