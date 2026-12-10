import pytest
from fastapi.testclient import TestClient

from citedanswer.api import create_app
from citedanswer.bm25 import BM25
from citedanswer.chunking import chunk_text
from citedanswer.evaluate import evaluate
from citedanswer.llm import LLM, NO_ANSWER, extractive_answer
from citedanswer.store import Store
from citedanswer.text import tokenize


def test_tokenize_strips_accents_and_stopwords():
    assert tokenize("Le Résumé of the Café") == ["resume", "cafe"]


def test_chunk_overlap_and_bounds():
    text = " ".join(str(i) for i in range(100))
    chunks = chunk_text("d", text, size=40, overlap=10)
    assert chunks[0].text.split()[30:] == chunks[1].text.split()[:10]
    assert chunks[-1].text.split()[-1] == "99"
    assert chunk_text("d", "   ") == []
    with pytest.raises(ValueError):
        chunk_text("d", "a b", size=5, overlap=5)


def test_bm25_ranks_relevant_first():
    idx = BM25(["cats purr softly", "dogs bark loudly", "stock market news"])
    s = idx.scores("why do dogs bark")
    assert s.index(max(s)) == 1
    assert idx.scores("zzz") == [0.0, 0.0, 0.0]


def _store():
    s = Store()
    s.add("refunds", "Refunds are issued within 5 business days to the original payment method.")
    s.add("shipping", "Standard shipping takes 2 to 4 days. Orders above 500 DH ship free.")
    return s


def test_store_search_and_remove():
    s = _store()
    assert s.search("free shipping")[0].chunk.doc_id == "shipping"
    assert s.remove("shipping") and not s.remove("shipping")
    assert s.search("free shipping") == []


def test_extractive_answer_cites_source():
    hits = _store().search("when are refunds issued")
    ans = extractive_answer("when are refunds issued", hits)
    assert "5 business days" in ans and "[1]" in ans


def client():
    return TestClient(create_app(_store(), LLM(None, None, None)))


def test_api_grounded_answer_has_sources():
    r = client().post("/query", json={"question": "Is shipping free above 500 DH?"}).json()
    assert r["grounded"] and r["sources"][0]["doc_id"] == "shipping"


def test_api_refuses_when_not_in_docs():
    r = client().post("/query", json={"question": "What is the capital of Peru?"}).json()
    assert r == {"answer": NO_ANSWER, "grounded": False, "sources": []}


def test_api_answers_single_document_corpus():
    # regression: BM25 scores scale with corpus size, so a one-document corpus
    # must not fall under a fixed relevance floor
    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days to the original payment method.")
    c = TestClient(create_app(store, LLM(None, None, None)))
    r = c.post("/query", json={"question": "refunds"}).json()
    assert r["grounded"] and r["sources"][0]["doc_id"] == "refunds"


def test_singular_query_matches_plural_document():
    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days.")
    hits = store.search("refund", 3)
    assert hits and hits[0].chunk.doc_id == "refunds"


def test_api_add_delete_and_validation():
    c = client()
    assert c.post("/documents", json={"id": "x", "text": "Opening hours are 9 to 5."}).json()["chunks"] == 1
    assert c.delete("/documents/x").status_code == 200
    assert c.delete("/documents/x").status_code == 404
    assert c.post("/query", json={"question": ""}).status_code == 422
    assert c.get("/health").json()["llm"] is False


def test_llm_backend_error_gives_502(monkeypatch):
    import citedanswer.llm as m

    def boom(*a, **k):
        raise m.httpx.ConnectError("down")

    monkeypatch.setattr(m.httpx, "post", boom)
    c = TestClient(create_app(_store(), LLM("http://x/v1", "k", "m")))
    assert c.post("/query", json={"question": "free shipping"}).status_code == 502


def test_evaluate_metrics():
    r = evaluate(_store(), [{"question": "free shipping", "doc": "shipping"},
                            {"question": "refunds days", "doc": "refunds"},
                            {"question": "free shipping", "doc": "refunds"}], k=1)
    assert r["hit@1"] == pytest.approx(2 / 3)


def test_extractive_answer_skips_near_miss_hits():
    from citedanswer.chunking import Chunk
    from citedanswer.store import Hit
    top = Hit(Chunk("refunds", "refunds#0", "Refunds are issued within 5 business days.", 0), 1.0)
    near = Hit(Chunk("returns", "returns#0", "We do not refund digital goods.", 0), 0.4)
    answer = extractive_answer("refunds", [top, near])
    assert answer.startswith("Refunds are issued")
    assert "[2]" not in answer          # the near-miss is not used for the answer


def test_extractive_answer_prefers_the_distinctive_term():
    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days.")
    store.add("shipping", "Shipping takes 5 business days for orders placed before noon.")
    hits = store.search("how long do refunds take", 3)
    answer = extractive_answer("how long do refunds take", hits)
    assert answer.startswith("Refunds are issued")   # not the shipping sentence


def _three_doc_store():
    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days.")
    store.add("shipping", "Shipping takes 5 business days for orders placed before noon.")
    store.add("freeship", "Shipping is free above 500 DH.")
    return store


def test_two_part_question_answers_both_parts():
    store = _three_doc_store()
    question = "How long do refunds take and is shipping free?"
    hits = store.search(question, 4)
    answer = extractive_answer(question, hits)
    assert "Refunds are issued within 5 business days." in answer
    assert "free above 500 DH" in answer


def test_two_part_question_through_the_api():
    store = _three_doc_store()
    c = TestClient(create_app(store, LLM(None, None, None)))
    r = c.post("/query", json={"question": "How long do refunds take and is shipping free?"}).json()
    assert r["grounded"]
    assert "Refunds are issued" in r["answer"] and "free above 500 DH" in r["answer"]


def test_answer_band_is_exposed_by_create_app():
    seen = {}

    class RecordingLLM:
        enabled = False

        def answer(self, question, hits, min_rel=0.6):
            seen["min_rel"] = min_rel
            return "answer"

    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days.")
    c = TestClient(create_app(store, RecordingLLM(), answer_band=0.9))
    c.post("/query", json={"question": "refunds"})
    assert seen["min_rel"] == 0.9


def test_answer_keeps_document_order_within_one_hit():
    store = Store()
    store.add("shipping", "International shipping is not available yet. Orders above 500 DH ship free.")
    answer = extractive_answer("Is shipping free?", store.search("Is shipping free?", 3))
    assert answer == "International shipping is not available yet. [1] Orders above 500 DH ship free. [1]"


def test_one_topic_joined_by_and_is_not_split():
    from citedanswer.llm import _question_parts
    for question in ["refunds and returns policy", "what are the refund and return rules?",
                     "R and D refund policy"]:
        assert len(_question_parts(question)) == 1, question


def test_second_sentence_from_the_same_hit_is_kept():
    store = Store()
    store.add("refunds", "You can ask for a refund within 30 days. Refunds are issued within 5 business days.")
    answer = extractive_answer("How long do I have to ask for a refund?",
                               store.search("How long do I have to ask for a refund?", 3))
    assert "within 30 days" in answer and "5 business days" in answer


def test_three_part_question_keeps_all_three_parts():
    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days.")
    store.add("shipping", "Shipping takes 5 business days for orders placed before noon.")
    store.add("freeship", "Shipping is free above 500 DH.")
    store.add("hours", "Our support desk answers Monday to Friday.")
    question = "How long do refunds take, is shipping free, and what are your support hours?"
    answer = extractive_answer(question, store.search(question, 4))
    assert "Refunds are issued" in answer
    assert "free above 500 DH" in answer
    assert "Monday to Friday" in answer


def test_below_band_hit_can_still_answer_when_it_matches_better():
    # documents the weighting: the band is a floor on a hit's weight, not a filter
    from citedanswer.chunking import Chunk
    from citedanswer.store import Hit
    top = Hit(Chunk("refunds", "refunds#0", "Refunds are issued within 5 business days.", 0), 1.0)
    near = Hit(Chunk("returns", "returns#0", "We do not refund digital goods.", 0), 0.4)
    answer = extractive_answer("refunds digital goods", [top, near])
    assert "digital goods" in answer


def test_pre_rename_env_names_still_configure_the_llm(monkeypatch):
    from citedanswer.llm import LLM
    for name in ("CITEDANSWER_LLM_BASE_URL", "CITEDANSWER_LLM_API_KEY", "CITEDANSWER_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROUNDEDRAG_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("GROUNDEDRAG_LLM_API_KEY", "k")
    monkeypatch.setenv("GROUNDEDRAG_LLM_MODEL", "m")
    llm = LLM.from_env()
    assert llm.enabled and llm.model == "m"


def test_new_env_names_win_over_the_old_ones(monkeypatch):
    from citedanswer.llm import LLM
    monkeypatch.setenv("GROUNDEDRAG_LLM_MODEL", "old")
    monkeypatch.setenv("CITEDANSWER_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("CITEDANSWER_LLM_API_KEY", "k")
    monkeypatch.setenv("CITEDANSWER_LLM_MODEL", "new")
    assert LLM.from_env().model == "new"
