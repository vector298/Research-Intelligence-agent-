"""PDF -> list of (section name, text). Uses font size and weight to find headings."""
import re
from collections import Counter
from pathlib import Path
import pymupdf

NUMBERED = re.compile(r"^(\d{1,2}(\.\d{1,2}){0,2}\.?|[A-H](\.\d{1,2})?\.?)\s+[A-Z]")
KNOWN = {"abstract", "introduction", "related work", "background", "method", "methods", "experiments",
         "results", "discussion", "conclusion", "conclusions", "limitations", "acknowledgements",
         "acknowledgments", "references", "bibliography", "appendix"}
SKIP = ("references", "bibliography", "acknowledg", "contents")
BOLD = 16                                   

def rows(page):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_LIGATURES   # "ﬁ" -> "fi"
    for block in page.get_text("dict", flags=flags)["blocks"]:
        row, base = [], None
        for line in block.get("lines", []):
            if abs(line["dir"][1]) > 0.1:   
                continue
            y = line["bbox"][3]
            if row and abs(y - base) > 3:
                yield join(row)
                row = []
            row.append(line["spans"])
            base = y
        if row:
            yield join(row)

def join(row):
    spans = [s for line in row for s in line if s["text"].strip()]
    text = " ".join("".join(s["text"] for s in line).strip() for line in row)
    if not spans:
        return "", 0.0, False
    return " ".join(text.split()), max(s["size"] for s in spans), all(s["flags"] & BOLD for s in spans)

def is_heading(text, size, bold, body) -> bool:
    if not 3 < len(text) < 80 or re.search(r"\.{3}|\d$", text):    
        return False
    named = text.lower().strip(" .:") in KNOWN
    return (named or bool(NUMBERED.match(text))) and (bold or size > body + 0.8)

def extract_sections(path: Path) -> list[tuple[str, str]]:
    with pymupdf.open(path) as doc:
        all_rows = [r for page in doc for r in rows(page) if r[0]]
    if not all_rows:
        return []
    sizes = Counter()
    for text, size, _ in all_rows:
        sizes[round(size, 1)] += len(text)
    body = sizes.most_common(1)[0][0]

    sections, name, lines = [], "Front matter", []
    for text, size, bold in all_rows:
        if is_heading(text, size, bold, body):
            sections.append((name, lines))
            name, lines = text, []
        elif sum(c.isalpha() for c in text) > 0.5 * len(text):      
            lines.append(text)
    sections.append((name, lines))
    return [(n, re.sub(r"(\w)- (?=[a-z])", r"\1", " ".join(ls)))    
            for n, ls in sections
            if ls and not any(s in n.lower() for s in SKIP)]