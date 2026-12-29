"""python -m ria.pipeline.build_chunks"""
import json
from ria.config import CHUNKS, PDFS
from ria.processing.chunk import chunk_section
from ria.processing.pdf import extract_sections
from ria.store import load_papers

def main():
    n_pdf = n_chunks = 0
    with CHUNKS.open("w", encoding="utf-8") as out:
        for p in load_papers():
            sections = [("Abstract", p.abstract)]       
            pdf = PDFS / f"{p.arxiv_id}.pdf"
            if pdf.exists():
                try:
                    found = extract_sections(pdf)
                    n_pdf += 1
                    sections += [(n, t) for n, t in found
                                 if n != "Front matter" and "abstract" not in n.lower()]
                except Exception as e:                   
                    print("could not read", pdf.name, e)
            i = 0
            for name, text in sections:
                for piece in chunk_section(text):
                    if name != "Abstract" and len(piece.split()) < 20:
                        continue
                    out.write(json.dumps({"chunk_id": f"{p.arxiv_id}:{i}", "arxiv_id": p.arxiv_id,
                                          "title": p.title, "year": p.year, "section": name,
                                          "text": piece}) + "\n")
                    i += 1
            n_chunks += i
    print(f"{n_pdf} PDFs read, {n_chunks} chunks written to {CHUNKS}")

if __name__ == "__main__":
    main()