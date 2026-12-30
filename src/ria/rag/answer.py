"""python -m ria.rag.answer "How does DPR choose negative passages?" """
import re, sys
from ria.llm import chat

SYSTEM = """You answer questions about research papers using only the numbered sources.
Put the source number after every claim, like [2]. Use no outside knowledge.
Do not expand an abbreviation unless a source does.
If the sources do not contain the answer, reply exactly: Not found in the corpus.
Keep the answer under 120 words."""

def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(f"[{i}] {c['title']} ({c['year']}), {c['section']}\n{c['text']}"
                          for i, c in enumerate(chunks, 1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"

def check_citations(text: str, n: int) -> tuple[set[int], set[int]]:
    """Return (valid, invalid) source numbers used in the answer."""
    used = {int(x) for group in re.findall(r"\[([\d,\s]+)\]", text) for x in re.findall(r"\d+", group)}
    return {u for u in used if 1 <= u <= n}, {u for u in used if not 1 <= u <= n}

def answer(question: str, search, k: int = 5) -> dict:
    chunks = search(question, k)
    text = chat(SYSTEM, build_prompt(question, chunks))
    if "not found in the corpus" in text.lower():
        return {"answer": "Not found in the corpus.", "sources": {}, "invalid": set()}
    good, bad = check_citations(text, len(chunks))
    return {"answer": text, "sources": {i: chunks[i - 1] for i in sorted(good)}, "invalid": bad}

if __name__ == "__main__":
    from ria.retrieval.search import reranked_search
    r = answer(sys.argv[1], reranked_search)
    print(r["answer"], "\n")
    for i, c in r["sources"].items():
        print(f"[{i}] {c['title']} ({c['year']}), {c['section']}, arXiv:{c['arxiv_id']}")
    if r["invalid"]:
        print("WARNING: cites sources that do not exist:", r["invalid"])