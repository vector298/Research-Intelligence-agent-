"""python -m ria.pipeline.download_pdfs --limit 200"""
import argparse
import httpx
from ria.collectors.arxiv import download_pdf
from ria.config import PDFS
from ria.store import load_papers

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()
    PDFS.mkdir(parents=True, exist_ok=True)
    ok = 0
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for n, p in enumerate(load_papers()[:a.limit], 1):
            try:
                ok += download_pdf(client, p.arxiv_id)
            except httpx.HTTPError as e:
                print("skipped", p.arxiv_id, e)
            if n % 20 == 0:
                print(f"{n} tried, {ok} on disk")
    print(f"done: {ok} PDFs in {PDFS}")

if __name__ == "__main__":
    main()