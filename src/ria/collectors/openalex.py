"""Search OpenAlex for arXiv papers and turn each record into plain fields."""
import json, re
import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
from ria.config import OPENALEX_API_KEY, RAW

URL = "https://api.openalex.org/works"
ARXIV_ID = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5})", re.I)

def worth_retrying(e: BaseException) -> bool:
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code in (429, 500, 502, 503)
    return isinstance(e, httpx.TransportError)

@retry(retry=retry_if_exception(worth_retrying), stop=stop_after_attempt(5),
       wait=wait_exponential(min=2, max=60), reraise=True)
def get_page(client: httpx.Client, params: dict) -> dict:
    r = client.get(URL, params=params, headers={"Authorization": f"Bearer {OPENALEX_API_KEY}"})
    r.raise_for_status()
    return r.json()

def search(phrase: str, years: str, limit: int) -> list[dict]:
    """Return raw OpenAlex records, most cited first. Every page is cached on disk."""
    folder = RAW / "openalex"
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"\W+", "-", f"{phrase} {years}".lower()).strip("-")
    works, cursor, page = [], "*", 0
    with httpx.Client(timeout=30) as client:
        while cursor and len(works) < limit:
            cache = folder / f"{slug}-{page:03}.json"
            if cache.exists():
                data = json.loads(cache.read_text(encoding="utf-8"))
            else:
                data = get_page(client, {
                    "search.title_and_abstract": f'"{phrase}"',
                    "filter": f"indexed_in:arxiv,has_abstract:true,publication_year:{years}",
                    "sort": "cited_by_count:desc", "per_page": 100, "cursor": cursor})
                cache.write_text(json.dumps(data), encoding="utf-8")
            if not data["results"]:
                break
            works += data["results"]
            cursor, page = data["meta"].get("next_cursor"), page + 1
    return works[:limit]

def rebuild_abstract(index):
    pairs = []
    for word, positions in (index or {}).items():
            for p in positions:
                pairs.append((p,word))
    pairs.sort()
    return " ".join(word for p, word in pairs)
def find_arxiv_id(work: dict) -> str | None:
    urls = [work.get("doi") or ""]
    for loc in work.get("locations") or []:
        urls += [loc.get("landing_page_url") or "", loc.get("pdf_url") or ""]
    for u in urls:
        if m := ARXIV_ID.search(u):
            return m.group(1)
    return None

def to_fields(work: dict) -> dict:
    source = (work.get("primary_location") or {}).get("source") or {}
    return {
        "arxiv_id": find_arxiv_id(work),
        "openalex_ids": [work["id"].rsplit("/", 1)[-1]],
        "doi": (work.get("doi") or "").lower().removeprefix("https://doi.org/") or None,
        "title": work.get("display_name") or work.get("title") or "",
        "abstract": rebuild_abstract(work.get("abstract_inverted_index")),
        "authors": [a["author"]["display_name"] for a in work.get("authorships") or []
                    if a.get("author", {}).get("display_name")],
        "year": work.get("publication_year"),
        "venue": source.get("display_name"),
        "topics": [t["display_name"] for t in work.get("topics") or []],
        "references": [r.rsplit("/", 1)[-1] for r in work.get("referenced_works") or []],
        "cited_by_count": work.get("cited_by_count") or 0,
    }  