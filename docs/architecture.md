# System Architecture

## Overview
The Research Intelligence Agent answers research questions with answers grounded
in retrieved, cited evidence. It combines three retrieval strategies (vector +
keyword search, graph traversal, external academic APIs). A small language model
(SLM) routes each query to the right strategy, and a large language model (LLM)
synthesizes the final answer.

## High-Level Flow

```mermaid
flowchart TD
    subgraph Offline["Offline: ingestion"]
        A[OpenAlex / arXiv APIs] --> B[Metadata collection and validation]
        B --> C[PDF extraction: PyMuPDF + OCR]
        C --> D[Chunking + embeddings]
        C --> E[Entity and relation extraction]
        D --> F[(Vector DB: Qdrant / pgvector + BM25 index)]
        E --> G[(Neo4j knowledge graph)]
    end

    subgraph Online["Online: query time"]
        Q[User query] --> R[SLM router]
        R -->|semantic / factual| H[Hybrid retrieval: vector + BM25 + RRF]
        R -->|structural / citation| I[GraphRAG: Cypher multi-hop]
        R -->|recent literature| J[MCP tools: external academic APIs]
        H --> K[Candidate fusion]
        I --> K
        J --> K
        K --> L[Cross-encoder reranker]
        L --> M[LLM synthesis with citations]
        M --> N[React frontend]
    end

    F --> H
    G --> I
    F -.->|text evidence for subgraph| I
```

## Component Responsibilities

| Component | Responsibility | Module |
|---|---|---|
| Collectors (OpenAlex, arXiv) | Fetch paper metadata, normalize to a common schema | 1 |
| Validation + dedup | Reject bad records, merge duplicates by DOI / arXiv ID / title | 1 |
| Ingestion pipeline | PDF to text, section-aware chunking, embeddings | 2 |
| Vector DB | Dense nearest-neighbor retrieval over chunks | 2 |
| BM25 index | Exact-term retrieval for technical terminology | 3 |
| RRF fusion | Merge vector and BM25 ranked lists | 3 |
| Cross-encoder | Rerank top-k candidates for precision | 3 |
| Neo4j graph | Store Paper/Author/Method/Dataset/Topic/Venue nodes and relations | 4 |
| GraphRAG | Multi-hop traversal, then fetch text evidence for the subgraph | 4 |
| SLM router | Classify query intent, choose retrieval path | 5 |
| MCP tools | Wrap external academic APIs as callable tools | 5 |
| LangGraph | Stateful orchestration of all steps | 6 |
| LLM | Multi-document synthesis, grounded in retrieved evidence only | 6 |
| FastAPI + React | API, cited answers, graph visualization | 7 |
| Evaluation | Retrieval and generation metrics, ablations, profiling | 8 |

## Scope of the Current Module
Only the offline "collection and validation" stage is built now (Tasks 4–9):
metadata schema, collectors, cleaning/dedup, corpus pipeline and corpus report.
Everything else in this document is the target design and will be built in
later modules.