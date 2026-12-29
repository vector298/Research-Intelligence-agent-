import re

def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]

def chunk_section(text: str, max_words: int = 120, overlap_words: int = 25) -> list[str]:
    """Pack whole sentences up to max_words. The next chunk repeats the last few sentences."""
    pieces = []
    for s in split_sentences(text):                      # cut a runaway "sentence" into parts
        words = s.split()
        pieces += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    chunks, current, fresh = [], [], False
    size = lambda xs: sum(len(x.split()) for x in xs)
    for s in pieces:
        if fresh and size(current) + len(s.split()) > max_words:
            chunks.append(" ".join(current))
            tail = []
            while current and size(tail) + len(current[-1].split()) <= overlap_words:
                tail.insert(0, current.pop())
            current, fresh = tail, False
        current.append(s)
        fresh = True
    if fresh:
        chunks.append(" ".join(current))
    return chunks