"""Everything that touches arXiv goes through one limiter: 1 request per 3 seconds."""
import re, time
import feedparser, httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
from ria.collectors.openalex import worth_retrying
from ria.config import PDFS, RAW

API = "https://export.arxiv.org/api/query"
_last = 0.0

@retry(retry=retry_if_exception(worth_retrying), stop=stop_after_attempt(5),
       wait=wait_exponential(min=5, max=120), reraise=True)
def polite_get(client: httpx.Client, url: str, **kw) -> httpx.Response:
    global _last
    time.sleep(max(0.0, _last + 3.1 - time.monotonic()))
    try:
        r = client.get(url, **kw)
        r.raise_for_status()
        return r
    finally:
        _last = time.monotonic()

def fetch_metadata(ids: list[str]) -> dict[str, dict]:
    """arXiv's own title and abstract for each ID, 100 IDs per request."""
    folder = RAW / "arxiv"
    folder.mkdir(parents=True, exist_ok=True)
    found = {}
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for i in range(0, len(ids), 100):
            batch = ids[i:i + 100]
            cache = folder / f"{batch[0]}-{batch[-1]}-{len(batch)}.xml"
            if not cache.exists():
                r = polite_get(client, API, params={"id_list": ",".join(batch), "max_results": 100})
                cache.write_bytes(r.content)
            for e in feedparser.parse(cache.read_bytes()).entries:
                if m := re.search(r"abs/(\d{4}\.\d{4,5})", e.get("id", "")):
                    found[m.group(1)] = {"title": e.title, "abstract": e.summary}
    return found

def download_pdf(client: httpx.Client, arxiv_id: str) -> bool:
    target = PDFS / f"{arxiv_id}.pdf"
    if target.exists():
        return True
    r = polite_get(client, f"https://arxiv.org/pdf/{arxiv_id}")
    if not r.content.startswith(b"%PDF"):
        return False
    part = target.with_suffix(".part")      # never leave a half-written .pdf behind
    part.write_bytes(r.content)
    part.rename(target)
    return True