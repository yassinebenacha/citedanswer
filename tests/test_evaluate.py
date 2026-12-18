"""The evaluation measures retrieval, answers, refusals and citations."""
import json
from pathlib import Path

import pytest

from citedanswer import evaluate as ev
from citedanswer.evaluate import evaluate, evaluate_answers, load_dir, load_items
from citedanswer.llm import LLM
from citedanswer.store import Store

ROOT = Path(__file__).resolve().parent.parent
EXTRACTIVE = LLM(None, None, None)


def _store():
    s = Store()
    s.add("refunds", "Refunds are issued within 5 business days.")
    s.add("shipping", "Orders above 500 DH ship free.")
    return s


ITEMS = [
    {"question": "When are refunds issued?", "doc": "refunds", "expect": ["5 business days"]},
    {"question": "Do orders ship free?", "doc": "shipping", "expect": ["500 DH"]},
    {"question": "Do orders ship free?", "doc": "refunds", "expect": ["10 days"]},   # wrong on purpose
    {"question": "What is the capital of Peru?", "answerable": False},
    {"question": "Are refunds issued in gold?", "answerable": False},                # answered: overlap
]


def test_answer_metrics_on_a_hand_checked_fixture():
    a = evaluate_answers(_store(), ITEMS, llm=EXTRACTIVE)
    assert a["mode"] == "extractive"
    assert (a["answerable"], a["unanswerable"]) == (3, 2)
    assert a["correct_refusal_rate"] == 0.5          # Peru refused, "gold" answered
    assert a["incorrect_refusal_rate"] == 0.0
    assert a["answer_correct_rate"] == round(2 / 3, 3)
    assert a["citation_precision"] == round(2 / 3, 3)  # item 3 cites shipping, expected refunds
    assert a["citation_coverage"] == round(2 / 3, 3)
    assert a["unsupported_answer_rate"] == 0.0 and a["errors"] == 0


def test_retrieval_metrics_skip_unanswerable_items_and_accept_doc_lists():
    r = evaluate(_store(), ITEMS + [{"question": "refunds and shipping", "doc": ["shipping", "refunds"]}], k=1)
    assert r["n"] == 4
    assert r["hit@1"] == pytest.approx(3 / 4)


def test_llm_errors_are_counted_not_treated_as_refusals():
    class Down:
        enabled = True

        def answer(self, question, hits, min_rel=0.6):
            raise ConnectionError("down")

    a = evaluate_answers(_store(), ITEMS[:2], llm=Down())
    assert a["errors"] == 2 and a["incorrect_refusal_rate"] == 0.0


def test_rejected_llm_answers_are_counted_by_reason():
    class Inventive:
        enabled = True

        def answer(self, question, hits, min_rel=0.6):
            return "It takes 3 weeks [9]."

    a = evaluate_answers(_store(), ITEMS[:2], llm=Inventive(), details=True)
    assert a["mode"] == "llm"
    assert a["rejected_by_citation_check"] == {"unknown_citation": 2}
    assert a["unsupported_answer_rate"] == 1.0
    assert [i["grounded"] for i in a["items"]] == [False, False]


def test_cli_prints_retrieval_and_answer_metrics(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate", str(ROOT / "examples/docs"),
                                     str(ROOT / "examples/questions.jsonl"), "-k", "1", "--answers"])
    for name in ("CITEDANSWER_LLM_BASE_URL", "CITEDANSWER_LLM_MODEL", "GROUNDEDRAG_LLM_BASE_URL",
                 "GROUNDEDRAG_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    ev.main()
    out = json.loads(capsys.readouterr().out)
    assert out["n"] == 4 and "hit@1" in out and out["answers"]["mode"] == "extractive"


# The README's "Measure" section quotes these numbers. If a change moves them,
# update the README table and this test together, and say why in the PR.
DOCUMENTED_BASELINE = {
    "retrieval_k3": {"n": 23, "hit@3": 0.957, "mrr": 0.935},
    "answers": {
        "correct_refusal_rate": 0.462,
        "incorrect_refusal_rate": 0.043,
        "answer_correct_rate": 0.826,
        "citation_precision": 0.913,
        "citation_coverage": 0.955,
        "unsupported_answer_rate": 0.0,
    },
    "answers_min_coverage_0.5": {
        "correct_refusal_rate": 0.615,
        "incorrect_refusal_rate": 0.087,
        "answer_correct_rate": 0.783,
    },
    "smoke_k1": {"n": 4, "hit@1": 0.75, "mrr": 0.75},
}


def test_the_documented_baseline_matches_a_real_run():
    store = Store()
    load_dir(store, ROOT / "examples/docs")
    items = load_items(ROOT / "examples/eval.jsonl")
    r = {k: round(v, 3) if isinstance(v, float) else v for k, v in evaluate(store, items, k=3).items()}
    assert r == DOCUMENTED_BASELINE["retrieval_k3"]
    a = evaluate_answers(store, items, llm=EXTRACTIVE)
    assert {k: a[k] for k in DOCUMENTED_BASELINE["answers"]} == DOCUMENTED_BASELINE["answers"]
    a = evaluate_answers(store, items, llm=EXTRACTIVE, min_coverage=0.5)
    assert {k: a[k] for k in DOCUMENTED_BASELINE["answers_min_coverage_0.5"]} == \
        DOCUMENTED_BASELINE["answers_min_coverage_0.5"]
    smoke = evaluate(store, load_items(ROOT / "examples/questions.jsonl"), k=1)
    assert {k: round(v, 3) if isinstance(v, float) else v for k, v in smoke.items()} == \
        DOCUMENTED_BASELINE["smoke_k1"]
