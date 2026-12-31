# Module 3: hybrid search and reranking

38 questions from eval/questions.jsonl.

| System | Recall@5 | MRR@10 | Median ms |
| --- | --- | --- | --- |
| dense | 0.526 | 0.506 | 15 |
| bm25 | 0.724 | 0.642 | 6 |
| hybrid | 0.711 | 0.618 | 32 |
| hybrid+rerank | 0.882 | 0.788 | 705 |

Reranking made the biggest difference. BM25 and hybrid are half a question apart,
so fusion alone didn't beat BM25. Reranking costs about 0.7 seconds a search.

37 of the 38 questions were drafted by an AI model and reviewed by me. Some use
the papers' own words, which probably helps BM25.