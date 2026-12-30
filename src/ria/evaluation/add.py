"""python -m ria.evaluation.add   (add your own test questions; empty question = stop)"""
import json
from collections import Counter
from ria.evaluation.make_questions import FILE
from ria.store import load_chunks

def papers_with(word: str, chunks: list[dict]) -> list[tuple[str, str]]:
    """Papers that mention the word, most mentions first. Plain word match, not our search."""
    word = word.lower()
    n = Counter((c["arxiv_id"], c["title"]) for c in chunks if word in (c["title"] + " " + c["text"]).lower())
    return [paper for paper, _ in n.most_common(10)]

def main():
    chunks = load_chunks()
    while question := input("\nQUESTION (Enter to stop): ").strip():
        picked = []
        while not picked:
            word = input("WORD to look up (Enter to skip this question): ").strip()
            if not word:
                break
            found = papers_with(word, chunks)
            for i, (pid, title) in enumerate(found, 1):
                print(f"  {i}. {title}  {pid}")
            numbers = input("NUMBERS that answer it, like 1 4 (Enter to try another word): ").split()
            picked = [found[int(n) - 1][0] for n in numbers if n.isdigit() and 1 <= int(n) <= len(found)]
        if not picked:
            print("skipped")
            continue
        row = {"question": question, "papers": list(dict.fromkeys(picked)), "source": "me", "reviewed": True}
        with FILE.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        print("saved,", len(FILE.read_text(encoding="utf-8").splitlines()), "questions in total")

if __name__ == "__main__":
    main()