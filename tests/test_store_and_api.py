"""Store safety under concurrency, input limits, and API details."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

import citedanswer.store as store_module
from citedanswer.api import create_app
from citedanswer.bm25 import BM25
from citedanswer.llm import LLM, NO_ANSWER
from citedanswer.store import Store


def _client(store=None, **kw):
    return TestClient(create_app(store or Store(), LLM(None, None, None), **kw))


# --- concurrency (audit B6) ----------------------------------------------------------

def test_search_during_a_remove_never_pairs_a_score_with_another_document(monkeypatch):
    # regression: scores came from the old index, chunks from the new list
    s = Store()
    s.add("alpha", "Alpha office opens at 8.")
    s.add("shipping", "Shipping is free above 500 DH.")
    s.add("support", "Support answers on Monday.")
    original = BM25.scores

    def scores_then_remove(self, query):
        out = original(self, query)
        s.remove("alpha")            # another request lands between scoring and pairing
        return out

    monkeypatch.setattr(BM25, "scores", scores_then_remove)
    hits = s.search("is shipping free", 4)
    assert [h.chunk.doc_id for h in hits] == ["shipping"]


def test_a_write_during_another_write_does_not_crash(monkeypatch):
    # regression: "dictionary changed size during iteration" when two adds overlapped
    s = Store()
    s.add("d0", "some text here")
    original = store_module.chunk_text
    errors, started = [], []

    def slow_chunk(doc_id, text, size, overlap):
        if not started:
            started.append(1)
            t = threading.Thread(target=lambda: s.add("intruder", "late text arrives"))
            t.start()
            time.sleep(0.2)          # let the other writer run in the middle of this one
            t.join()
        return original(doc_id, text, size, overlap)

    monkeypatch.setattr(store_module, "chunk_text", slow_chunk)
    try:
        s.add("d1", "more text")
    except Exception as e:  # pragma: no cover - the bug being guarded against
        errors.append(e)
    assert not errors
    assert set(s.docs) == {"d0", "d1", "intruder"}
    assert s.search("late text")[0].chunk.doc_id == "intruder"


def test_concurrent_readers_and_writers_stay_consistent():
    s = Store()
    s.add("shipping", "Shipping is free above 500 DH.")
    problems = []

    def writer(i):
        for j in range(40):
            s.add(f"w{i}-{j}", f"Unrelated note {j} about opening hours.")
            if j % 2:
                s.remove(f"w{i}-{j - 1}")

    def reader():
        for _ in range(80):
            for h in s.search("shipping free", 4):
                if "Shipping" not in h.chunk.text:
                    problems.append(h.chunk.chunk_id)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(3)]
    threads += [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not problems


def test_adding_a_document_only_tokenizes_that_document(monkeypatch):
    # audit B7: every add re-tokenized the whole corpus
    s = Store()
    for i in range(20):
        s.add(f"doc{i}", f"Document number {i} talks about refunds and shipping.")
    seen = []
    original = store_module.tokenize
    monkeypatch.setattr(store_module, "tokenize", lambda text: seen.append(text) or original(text))
    s.add("new", "A brand new policy about returns.")
    assert seen == ["A brand new policy about returns."]


def test_the_incremental_index_equals_one_built_from_scratch():
    s = Store(chunk_size=12, overlap=4)
    s.add("a", "Refunds are issued within 5 business days. Digital goods are not refundable.")
    s.add("b", "Shipping is free above 500 DH. Standard shipping takes 2 to 4 days.")
    s.add("c", "Support answers Monday to Friday. Refunds and returns go through support.")
    s.add("a", "Refunds take 10 business days now.")          # replace
    s.remove("b")
    s.add("d", "Returns are accepted within 30 days. Refunds follow returns.")
    chunks, index = s._snapshot
    fresh = BM25([c.text for c in chunks])
    assert index.idf == fresh.idf and index.lens == fresh.lens and index.avgdl == fresh.avgdl
    for q in ["refunds", "returns within 30 days", "support monday", "shipping"]:
        assert index.scores(q) == fresh.scores(q)
    s.remove("a"), s.remove("c"), s.remove("d")
    assert s._snapshot == ((), None) and not s._df


# --- input limits and API details (audit B7, B8) -------------------------------------

def test_question_and_document_limits_are_enforced():
    c = _client(max_question_chars=50, max_document_chars=100)
    assert c.post("/query", json={"question": "x" * 51}).status_code == 422
    assert c.post("/documents", json={"id": "big", "text": "word " * 25}).status_code == 422
    assert c.post("/documents", json={"id": "ok", "text": "Shipping is free."}).status_code == 200
    assert c.post("/query", json={"question": "Is shipping free?"}).status_code == 200


def test_default_limits():
    c = _client()
    assert c.post("/query", json={"question": "x" * 2_001}).status_code == 422
    assert c.post("/query", json={"question": "x" * 2_000}).status_code == 200


def test_a_document_id_with_a_slash_can_be_deleted():
    # regression: DELETE /documents/{doc_id} could not match "policies/refunds"
    c = _client()
    c.post("/documents", json={"id": "policies/refunds", "text": "Refunds take 5 days."})
    c.post("/documents", json={"id": "policies/returns", "text": "Returns take 30 days."})
    assert c.delete("/documents/policies/refunds").json() == {"deleted": "policies/refunds"}
    assert c.delete("/documents/policies%2Freturns").status_code == 200
    assert c.get("/health").json()["documents"] == 0


def test_adding_an_existing_id_replaces_the_document():
    c = _client()
    c.post("/documents", json={"id": "refunds", "text": "Refunds take 5 business days."})
    c.post("/documents", json={"id": "refunds", "text": "Refunds take 10 business days."})
    r = c.post("/query", json={"question": "refunds"}).json()
    assert c.get("/health").json()["documents"] == 1
    assert [s["text"] for s in r["sources"]] == ["Refunds take 10 business days."]


def test_min_coverage_refuses_questions_mostly_absent_from_the_passages():
    store = Store()
    store.add("support", "Urgent order problems can be reported by phone.")
    question = "Do you sell refurbished phones?"           # only "phone" is in the passage
    assert _client(store).post("/query", json={"question": question}).json()["grounded"]
    r = _client(store, min_coverage=0.5).post("/query", json={"question": question}).json()
    assert r["answer"] == NO_ANSWER and r["grounded"] is False
    assert r["sources"] and not any(s["cited"] for s in r["sources"])
    r = _client(store, min_coverage=0.5).post("/query", json={"question": "How are urgent problems reported?"})
    assert r.json()["grounded"]


def test_openapi_documents_the_response_shape():
    schema = _client().get("/openapi.json").json()["components"]["schemas"]
    assert set(schema["SourceOut"]["properties"]) == {"n", "chunk_id", "doc_id", "score", "text", "cited"}
    assert set(schema["QueryOut"]["properties"]) == {"answer", "grounded", "sources"}


def test_only_llm_failures_are_reported_as_502(monkeypatch):
    import citedanswer.llm as llm_module

    store = Store()
    store.add("shipping", "Shipping is free above 500 DH.")

    def down(*a, **k):
        raise llm_module.httpx.ConnectError("down")

    monkeypatch.setattr(llm_module.httpx, "post", down)
    c = TestClient(create_app(store, LLM("http://llm.test/v1", None, "m")), raise_server_exceptions=False)
    r = c.post("/query", json={"question": "Is shipping free?"})
    assert r.status_code == 502 and r.json() == {"detail": "LLM backend error: ConnectError"}

    def broken_search(self, query, k=4):
        raise KeyError("a bug in retrieval")

    monkeypatch.setattr(Store, "search", broken_search)
    assert c.post("/query", json={"question": "Is shipping free?"}).status_code == 500


@pytest.mark.parametrize("path", ["/documents/nope", "/documents/a/b"])
def test_deleting_an_unknown_document_is_404(path):
    assert _client().delete(path).status_code == 404
