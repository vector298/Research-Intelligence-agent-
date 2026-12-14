# Technology Stack Decisions
 
Status: draft, researched December 2026. Pricing, limits and versions change, so recheck anything that matters before relying on it.
 
## 1. Paper sources: OpenAlex vs arXiv
 
| | OpenAlex | arXiv |
|---|---|---|
| Coverage | All fields, scholarly metadata at large scale | Preprints only, strong in CS/ML/physics/maths |
| Access | Free API key required (since Feb 2026), passed as `api_key` | No key |
| Limits | Free key gets a small daily dollar budget (about $1/day), max 100 req/s. Use `per_page=100` to stretch it | 1 request per 3 seconds, one connection at a time |
| Response format | JSON | Atom XML (parse with `feedparser`) |
| Pagination | Cursor/page based | `start` + `max_results`, slices up to 2,000, hard cap of 30,000 results per query |
| Citation data | Yes (citation counts, referenced works), which is useful for CITES edges in Module 4 | None |
| Full text | Metadata plus links. Bulk PDFs through its content API cost credits | Free PDFs for every paper |
| Known risks | Credit budget runs out on large pulls | Reports of 429 errors in 2026 even when under the documented rate |
| Licence | Metadata is CC0 | Metadata is CC0 |
 
Decision: use both. OpenAlex is the main metadata source (citations, venues, topics). arXiv supplies open full-text PDFs for ingestion (Module 2). Implement our own clients with `httpx` + `tenacity` backoff, cache raw responses, and respect the 3-second arXiv spacing with a single shared limiter.
 
Notes:
- Store the key as `OPENALEX_API_KEY` in `.env` (already gitignored).
- Abstracts have historically come back as an inverted index in OpenAlex. Verify against a real response and reconstruct to plain text in the collector.
 
## 2. Vector database: Qdrant vs pgvector
 
| | Qdrant | pgvector |
|---|---|---|
| Hybrid search | Native: named dense vector + sparse BM25 vector (IDF modifier) on the same point, server-side RRF fusion in one query | Needs Postgres full-text (`tsvector`, which is not true BM25) plus RRF written by hand in SQL |
| Setup | Local embedded mode (no server) for development, Docker for deployment | Needs a Postgres server with the extension |
| Fit with plan | Covers vector index, BM25 index and fusion in one place | Better if we already needed Postgres for other data |
| Limits | One more service to run | More manual work for hybrid and BM25 |
 
Decision: Qdrant. It collapses "vector DB + BM25 index + RRF" into one system, and the BM25-only and dense-only modes give us the isolated baselines Module 3 needs for the ablation.
 
Caveat worth testing, not assuming: published results show equal-weight RRF does not always beat dense-only retrieval. Our evaluation in Module 8 should measure it on our own corpus.
 
Resource estimate (ours, not measured): 2,000 papers at roughly 500-token chunks is on the order of 100k-200k chunks. At 768 dimensions in float32 that is roughly 0.6 GB of raw vectors at the high end, fine for a laptop.
 
## 3. Embedding models (Sentence Transformers)
 
| Model | Dim | Notes |
|---|---|---|
| all-MiniLM-L6-v2 | 384 | Tiny and fast, runs on CPU. Good for pipeline testing, weaker quality |
| BGE-base-en-v1.5 | 768 | Strong general retriever, moderate size. Uses a query prefix |
| BGE-large-en-v1.5 | 1024 | Better quality, slower |
| Qwen3-Embedding 0.6B / 4B / 8B | 1024-4096 | Current-generation LLM-based embedders, 0.6B is laptop-friendly |
| SPECTER2 | 768 | Trained on citation links, strong for paper-to-paper similarity, uses task adapters (separate ad-hoc query adapter) |
| SPECTER3 (Dec 2026) | n/a | New family (270M / 0.6B / 4B). Too new to depend on yet |
 
Decision: develop with all-MiniLM-L6-v2, then benchmark BGE-base-en-v1.5 and Qwen3-Embedding-0.6B (optionally SPECTER2) on our 50-100 question eval set in Module 2 and pick by measured Recall@K / MRR. Recent work reports that modern general embedders beat SPECTER2 on scientific retrieval, so we should not assume the domain-specific model wins.
 
Constraint: the Qdrant collection's vector size must match the chosen model's dimension, so changing models means re-embedding.
 
## 4. Knowledge graph: Neo4j
 
| | Neo4j Community (Docker, self-hosted) | AuraDB Free (cloud) |
|---|---|---|
| Cost | Free | Free |
| Limits | Machine resources | 200,000 nodes, 400,000 relationships, 1 database, 1 GB storage, no SLA |
| Pros | No size cap, matches the Docker deployment goal in Module 8 | No install, easy to share with teammates |
| Cons | We run it ourselves | Size caps can bite once entity extraction adds many nodes |
 
Decision: Neo4j Community in Docker for development. AuraDB Free is a fallback for sharing a demo, but the size caps are a risk if we import every citation edge and extracted entity. Cypher is used for all graph queries.
 
## 5. Language models
 
### SLM (query router)
- Candidate: SmolLM3-3B (fully open, 3B parameters, competitive with some 4B models, hybrid reasoning). Check the licence on its model card.
- Alternatives: Qwen3 1.7B/4B, SmolLM2-1.7B.
- Resource notes: a 3B model fits on a single consumer GPU. On CPU generation is slow (single-digit tokens/second) and fine-tuning on CPU is impractical, so use a GPU or Colab for training.
- Research note: 1-4B models can classify routes quickly, but can fail on nuanced category boundaries, and our taxonomy has overlapping classes (semantic vs factual, comparative vs subgraph).
 
Plan: zero/few-shot SmolLM3-3B as the baseline router, then LoRA fine-tune a smaller model on a labelled set of queries across the six route types, and compare both in Module 8. A simple fine-tuned encoder classifier is a cheap extra baseline.
 
### LLM (synthesis)
Hosted API vs local open model. Open decision (see section 8). The pipeline should hide the model behind one interface so we can swap it.
 
## 6. Orchestration and external tools
 
- LangGraph for the stateful workflow (Module 6). Current releases are in the 1.x line. Not needed until then, so do not install it yet.
- MCP integration (Module 5): LangChain's MCP support is moving from the standalone `langchain-mcp-adapters` package into LangChain itself (beta). Check which is stable when we reach Module 5.
- MCP tools to build: arXiv search and OpenAlex lookup. The IEEE API is access-gated, so treat IEEE as optional.
 
## 7. Initial stack (finalised for Module 1-2)
 
| Layer | Choice |
|---|---|
| Language | Python 3.12 |
| Metadata sources | OpenAlex (primary), arXiv (primary for PDFs) |
| HTTP / parsing / validation | httpx, tenacity, feedparser, Pydantic |
| Vector + BM25 + fusion | Qdrant (local mode first, Docker later) |
| Embeddings | MiniLM for tests, benchmark BGE-base / Qwen3-0.6B (+SPECTER2) |
| Graph | Neo4j Community (Docker) |
| Router SLM | SmolLM3-3B baseline, LoRA fine-tune later |
| Orchestration | LangGraph (later) |
| Testing | pytest, pytest-httpx |
 
## 8. Open decisions
 
1. Where embeddings and SLM experiments will run (MacBook with Apple GPU backend, or the Windows laptop, depending on its GPU).
2. Hosted LLM API vs local model for synthesis (cost, rate limits, offline use).
3. Whether to add a small domain-specific corpus later in addition to the main one.
 