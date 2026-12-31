from ria.graph.extract import Entities, grounded
from ria.graph.normalise import build_map, learn_short_forms

def test_invented_entities_are_dropped():
    e = Entities(methods=[{"name": "BM25", "role": "USES"}, {"name": "GPT-9", "role": "USES"}],
                 datasets=["Natural Questions", "ImageNet"])
    kept = grounded(e, "We compare with BM25 on Natural Questions.")
    assert [m.name for m in kept.methods] == ["BM25"] and kept.datasets == ["Natural Questions"]

def test_spellings_of_one_dataset_become_one_node():
    m = build_map(["HotpotQA", "HotPotQA", "Hotpot QA dataset", "HotpotQA"])
    assert set(m.values()) == {"HotpotQA"}

def test_versions_stay_apart():
    m = build_map(["GPT-3", "GPT-4", "TREC DL19", "TREC DL20", "BERT", "BART"])
    assert len(set(m.values())) == 6

def test_short_forms_are_learnt_from_the_text():
    learnt = learn_short_forms(
        ["We use Tree of Clarifications (ToC) here.", "It scored high (See Table 2)."])
    assert learnt == {"tree of clarifications": "ToC"}
    assert build_map(["Tree of Clarifications", "ToC"], learnt)["Tree of Clarifications"] == "ToC"

def test_your_alias_file_has_the_last_word():
    m = build_map(["FiD", "Fusion-in-Decoder"], {"fusion in decoder": "FiD"})
    assert set(m.values()) == {"Fusion-in-Decoder"}

def test_long_and_short_names_become_one_node():
    m = build_map(["Dense Passage Retriever (DPR)", "Dense Passage Retriever", "DPR", "BM25+DPR"])
    assert m["Dense Passage Retriever (DPR)"] == m["Dense Passage Retriever"] == "DPR"
    assert m["BM25+DPR"] == "BM25+DPR"