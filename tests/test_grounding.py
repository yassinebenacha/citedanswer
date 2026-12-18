"""Citation and grounding checks: an answer is grounded only if it can be verified."""
import logging

import pytest
from fastapi.testclient import TestClient

import citedanswer.llm as llm_module
from citedanswer.api import create_app
from citedanswer.chunking import Chunk
from citedanswer.grounding import check_answer, is_refusal, neutralize_citations
from citedanswer.llm import LLM, NO_ANSWER, extractive_answer
from citedanswer.store import Hit, Store

REFUNDS = "Refunds are issued within 5 business days to the original payment method."
SHIPPING = "Standard shipping takes 2 to 4 days. Orders above 500 DH ship free."


def _hits(*texts):
    return [Hit(Chunk(f"d{i}", f"d{i}#0", t, 0), 1.0) for i, t in enumerate(texts, 1)]


def _store():
    s = Store()
    s.add("refunds", REFUNDS)
    s.add("shipping", SHIPPING)
    return s


class _Reply:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


@pytest.fixture
def llm_says(monkeypatch):
    """Point the LLM client at a fake backend that always replies `content`."""
    sent = {}

    def configure(content):
        def post(url, headers=None, timeout=None, json=None):
            sent.update(url=url, headers=headers, payload=json)
            return _Reply(content)

        monkeypatch.setattr(llm_module.httpx, "post", post)
        return TestClient(create_app(_store(), LLM("http://llm.test/v1", "test-key", "m")))

    configure.sent = sent
    return configure


# --- the audit's failing cases (B1), end to end through the API ---------------------

@pytest.mark.parametrize("reply, reason", [
    ("Refunds are issued within 30 days [7].", "unknown_citation"),
    ("Refunds take 30 days and are paid in cash.", "uncited_sentence"),
    ("Refunds are issued within 60 business days [1].", "unsupported_number"),
    ("Refunds are issued within 5 business days [1]. They are paid in gold.", "uncited_sentence"),
    ("Refunds are issued within 5 business days [0].", "unknown_citation"),
    ("Delivery drones operate nightly [1].", "no_shared_words"),
])
def test_llm_answer_failing_the_check_becomes_the_refusal(llm_says, reply, reason, caplog):
    c = llm_says(reply)
    with caplog.at_level(logging.WARNING, logger="citedanswer"):
        r = c.post("/query", json={"question": "How long do refunds take?"}).json()
    assert r["answer"] == NO_ANSWER and r["grounded"] is False
    assert r["sources"], "retrieved sources are still returned"
    assert not any(s["cited"] for s in r["sources"])
    assert reason in caplog.text
    assert reply not in caplog.text and "test-key" not in caplog.text


@pytest.mark.parametrize("reply", [
    "I could not find this in the provided documents",
    "i could not find this in the provided documents!",
    "I could not find this in the provided documents. However, refunds usually take 2 weeks.",
    '"I could not find this in the provided documents."',
])
def test_refusal_variants_are_refusals_and_extra_text_is_dropped(llm_says, reply):
    r = llm_says(reply).post("/query", json={"question": "How long do refunds take?"}).json()
    assert r["answer"] == NO_ANSWER and r["grounded"] is False


def test_empty_llm_answer_is_a_refusal(llm_says):
    r = llm_says("   ").post("/query", json={"question": "refunds"}).json()
    assert r["answer"] == NO_ANSWER and r["grounded"] is False


def test_null_llm_content_is_a_backend_error_not_an_answer(llm_says):
    assert llm_says(None).post("/query", json={"question": "refunds"}).status_code == 502


def test_valid_llm_answer_passes_and_marks_cited_sources(llm_says):
    c = llm_says("Refunds are issued within 5 business days [1].")
    r = c.post("/query", json={"question": "How long do refunds take?"}).json()
    assert r["grounded"] is True
    assert r["answer"] == "Refunds are issued within 5 business days [1]."
    assert [s["cited"] for s in r["sources"]] == [True] + [False] * (len(r["sources"]) - 1)


def test_valid_multi_source_llm_answer(llm_says):
    question = "How long do refunds take and is shipping free?"
    order = [h.chunk.doc_id for h in _store().search(question, 4)]
    n = {doc: i for i, doc in enumerate(order, 1)}
    reply = f"Refunds take 5 business days [{n['refunds']}]. Orders above 500 DH ship free [{n['shipping']}]."
    r = llm_says(reply).post("/query", json={"question": question}).json()
    assert r["grounded"] is True and r["answer"] == reply
    assert {s["doc_id"] for s in r["sources"] if s["cited"]} == {"refunds", "shipping"}


# --- the check itself ----------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "Refunds are issued within 5 business days [1].",
    "Refunds are issued within 5 business days. [1]",           # extractive style
    "Refunds take 5 business days [1][2].",
    "Refunds take 5 business days [1, 2].",
    "Refunds take 5 business days [ 1 ].",
    "- Refunds take 5 business days [1]\n- Orders above 500 DH ship free [2]",
    "1. Refunds take 5 business days [1]\n2. Orders above 500 DH ship free [2]",
    "Orders above 500 DH ship free [2], and refunds take 5 business days [1].",
])
def test_check_accepts_verifiable_answers(answer):
    assert check_answer(answer, _hits(REFUNDS, SHIPPING)).grounded, answer


def test_check_reports_cited_passages():
    v = check_answer("Orders above 500 DH ship free [2].", _hits(REFUNDS, SHIPPING))
    assert v.cited == frozenset({2})


@pytest.mark.parametrize("answer, reason", [
    ("Orders above 5,000 DH ship free [2].", "unsupported_number"),  # 5000 is not 500
    ("Orders above 500 DH ship free [1].", "unsupported_number"),    # 500 is in [2], not [1]
    ("Refunds take a while. [1] Shipping is instant.", "uncited_sentence"),
    ("Refunds take 5 business days [3].", "unknown_citation"),
    ("", "empty_answer"),
])
def test_check_rejects(answer, reason):
    assert check_answer(answer, _hits(REFUNDS, SHIPPING)).reason == reason


def test_check_normalizes_numbers():
    hits = _hits("The fee is 1,000 DH and support opens at 9:00.")
    assert check_answer("The fee is 1000 DH [1].", hits).grounded
    assert check_answer("Support opens at 09:00 [1].", hits).grounded


def test_stopword_only_sentences_need_no_citation_but_an_answer_needs_one():
    hits = _hits(REFUNDS)
    assert check_answer("It is. Refunds take 5 business days [1].", hits).grounded
    assert check_answer("It is so.", hits).reason == "uncited_sentence"


def test_question_coverage():
    from citedanswer.grounding import question_coverage
    hits = _hits(REFUNDS)
    assert question_coverage("refunds in gold", hits) == 0.5
    assert question_coverage("is it the", hits) == 0.0


def test_is_refusal():
    assert is_refusal(NO_ANSWER)
    assert is_refusal("I COULD NOT FIND THIS IN THE PROVIDED DOCUMENTS")
    assert not is_refusal("Refunds take 5 days [1].")


def test_neutralize_citations():
    assert neutralize_citations("see note [3] and [2, 4] or [1-3]") == "see note (3) and (2, 4) or (1-3)"
    assert neutralize_citations("an [array] stays") == "an [array] stays"


def test_extractive_answers_pass_the_same_check():
    # the no-LLM path is held to the same rule as the LLM path
    store = _store()
    for q in ["When are refunds issued?", "Is shipping free?", "How long do refunds take and is shipping free?"]:
        hits = store.search(q, 4)
        answer = extractive_answer(q, hits)
        assert check_answer(answer, hits).grounded, (q, answer)


def test_extractive_answer_cannot_forge_a_citation_from_document_text():
    store = Store()
    store.add("notes", "Refunds are issued within 5 business days [3].")
    hits = store.search("refunds", 4)
    answer = extractive_answer("refunds", hits)
    assert answer == "Refunds are issued within 5 business days (3). [1]"
    assert check_answer(answer, hits).grounded


def test_extractive_api_marks_only_cited_sources():
    store = Store()
    store.add("refunds", "Refunds are issued within 5 business days.")
    store.add("returns", "We do not refund digital goods.")
    c = TestClient(create_app(store, LLM(None, None, None)))
    r = c.post("/query", json={"question": "refunds"}).json()
    assert r["grounded"] and len(r["sources"]) == 2
    cited = [s for s in r["sources"] if s["cited"]]
    assert len(cited) == 1                      # both retrieved, one quoted
    assert f"[{cited[0]['n']}]" in r["answer"]
    assert cited[0]["text"].rstrip(".") in r["answer"]
