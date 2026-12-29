import httpx, pytest
from ria.collectors import arxiv, openalex
from ria.processing.clean import dedupe, validate
from ria.schema.paper import Paper

def row(**kw):
    base = dict(arxiv_id="2005.11401", openalex_ids=["W1"], title="Retrieval-Augmented Generation",
                abstract="word " * 40, authors=["A. Author"], year=2020)
    return base | kw

def test_abstract_is_rebuilt_in_order():
    assert openalex.rebuild_abstract({"models": [2], "We": [0], "train": [1, 3]}) == "We train models train"
    assert openalex.rebuild_abstract(None) == ""

@pytest.mark.parametrize("url", ["https://arxiv.org/abs/2005.11401v4",
                                 "https://doi.org/10.48550/arXiv.2005.11401"])
def test_arxiv_id_has_no_version(url):
    assert openalex.find_arxiv_id({"locations": [{"landing_page_url": url}]}) == "2005.11401"

def test_bad_rows_are_rejected_with_a_reason():
    good, bad = validate([row(), row(arxiv_id=None), row(abstract="too short")])
    assert len(good) == 1 and [b["why"][0].split(":")[0] for b in bad] == ["arxiv_id", "abstract"]

def test_duplicates_merge_and_keep_both_openalex_ids():
    a = Paper(**row(references=["W7"]))
    b = Paper(**row(arxiv_id="2005.99999", openalex_ids=["W2"], doi="10.1/x",
                    title="Retrieval Augmented  Generation!", references=["W7", "W8"]))
    [p] = dedupe([a, b])
    assert p.openalex_ids == ["W1", "W2"] and p.doi == "10.1/x" and p.references == ["W7", "W8"]

def test_retries_after_a_429(httpx_mock, monkeypatch):
    monkeypatch.setattr(openalex.get_page.retry, "sleep", lambda s: None)
    httpx_mock.add_response(status_code=429)
    httpx_mock.add_response(json={"results": [], "meta": {}})
    with httpx.Client() as c:
        assert openalex.get_page(c, {})["results"] == []

def test_pdf_that_is_really_html_is_not_saved(httpx_mock, monkeypatch, tmp_path):
    monkeypatch.setattr(arxiv, "PDFS", tmp_path)
    httpx_mock.add_response(content=b"<html>rate exceeded</html>")
    with httpx.Client() as c:
        assert arxiv.download_pdf(c, "2005.11401") is False
    assert list(tmp_path.iterdir()) == []