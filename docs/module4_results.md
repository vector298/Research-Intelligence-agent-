# Module 4: knowledge graph and GraphRAG

10 multi-hop questions from eval/multihop.jsonl.

| System | Recall@5 | MRR@10 | Median ms |
| --- | --- | --- | --- |
| hybrid+rerank | 0.100 | 0.067 | 768 |
| graphrag | 0.422 | 0.700 | 1703 |

GraphRAG found 12 of the 30 right papers. Text search found 1, because it
matches words and can't follow citations.

## Limits
- The LLM read 199 of the 674 papers. 13 of the 18 missed papers were unread.
- The author pattern only returns papers that propose a method.
- Surveys that list a dataset are sometimes counted as evaluating on it.
- Authors are matched by name, so two people named Yun Zhu became one.
- The LLM missed the main method in 8 of 199 papers and got roles wrong in 2.
  These are fixed by hand in config/corrections.json.
- 10 questions is a small test. An AI model drafted them and I reviewed them.