from ria.evaluation.metrics import recall_at, reciprocal_rank
from ria.index.bm25 import doc_vector, tokens, word_id
from ria.processing.chunk import chunk_section
from ria.rag.answer import check_citations
from ria.retrieval.search import rrf

def hit(cid):
    return {"chunk_id": cid, "arxiv_id": cid.split(":")[0]}

def test_chunks_keep_every_sentence_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))
    chunks = chunk_section(text, max_words=70, overlap_words=14)
    assert all(f"number {i} " in " ".join(chunks) for i in range(60))
    assert max(len(c.split()) for c in chunks) <= 70
    assert chunks[1].split(".")[0] in chunks[0]          # the overlap

def test_rrf_rewards_agreement():
    fused = rrf([[hit("a:0"), hit("b:0")], [hit("c:0"), hit("b:0")]])
    assert fused[0]["chunk_id"] == "b:0"                 # second in both beats first in one

def test_bm25_repeats_help_less_each_time():
    w = lambda n: dict(zip(*(lambda v: (v.indices, v.values))(doc_vector("rag " * n, 10))))[word_id("rag")]
    assert w(1) < w(2) < w(3) and w(2) - w(1) > w(3) - w(2)
    assert tokens("What is the ColBERT-v2 model?") == ["colbert", "v2", "model"]

def test_metrics_on_a_known_ranking():
    hits = [hit("a:0"), hit("a:1"), hit("b:0")]
    assert reciprocal_rank(hits, ["b"]) == 1 / 2         # a counts once, so b is second
    assert recall_at(3, hits, ["b", "z"]) == 0.5

def test_made_up_citations_are_caught():
    assert check_citations("DPR uses BERT [1, 2]. It is fast [9].", 5) == ({1, 2}, {9})