"""Evaluation: python -m citedanswer.evaluate docs_dir questions.jsonl [-k 3] [--answers]

Each line of questions.jsonl is a JSON object:

  {"question": "...", "doc": "expected_file.md"}                 answerable, one expected document
  {"question": "...", "doc": ["a.md", "b.md"], "expect": ["..."]} several documents, required answer text
  {"question": "...", "answerable": false}                       the documents do not contain the answer

Retrieval metrics (always printed, over the items that name a "doc"):
  hit@k  share of questions whose expected document is among the top-k retrieved chunks
  mrr    mean reciprocal rank of the first expected document (0 when it is not in the top k)

Answer metrics (--answers), produced exactly as POST /query does with its defaults.
The answer mode is the LLM when CITEDANSWER_LLM_* is configured, extractive otherwise:
  correct_refusal_rate    refused unanswerable questions / unanswerable questions
  incorrect_refusal_rate  refused answerable questions / answerable questions
  answer_correct_rate     grounded answers containing every "expect" string / answerable questions with "expect"
  citation_precision      citations pointing at an expected document / all citations (grounded answers to items with "doc")
  citation_coverage       grounded answers citing at least one expected document / grounded answers to items with "doc"
  unsupported_answer_rate answers refused by the citation check / answers produced (not declined)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .store import Store


def _expected(item: dict) -> list:
    doc = item.get("doc")
    if doc is None:
        return []
    return [doc] if isinstance(doc, str) else list(doc)


def _answerable(item: dict) -> bool:
    return bool(item.get("answerable", True))


def evaluate(store: Store, items: list[dict], k: int = 3) -> dict:
    """Retrieval metrics. Items without an expected "doc" are skipped."""
    items = [it for it in items if _expected(it)]
    hits_at_k, rr = 0, 0.0
    for it in items:
        docs = []
        for h in store.search(it["question"], k):
            if h.chunk.doc_id not in docs:
                docs.append(h.chunk.doc_id)
        ranks = [docs.index(d) for d in _expected(it) if d in docs]
        if ranks:
            hits_at_k += 1
            rr += 1 / (min(ranks) + 1)
    n = len(items) or 1
    return {"n": len(items), f"hit@{k}": hits_at_k / n, "mrr": rr / n}


# refusals that happen before there is an answer to check
_NOT_PRODUCED = ("no_relevant_passages", "low_coverage", "declined", "empty_answer")


def _rate(num: int, den: int):
    return round(num / den, 3) if den else None


def evaluate_answers(store: Store, items: list[dict], llm=None, details: bool = False,
                     **settings) -> dict:
    """Answer metrics, from the same pipeline the API runs. `settings` go to run_query."""
    from .llm import LLM
    from .pipeline import LLMBackendError, run_query

    llm = llm or LLM.from_env()
    answerable = [it for it in items if _answerable(it)]
    unanswerable = [it for it in items if not _answerable(it)]
    refused_ok = refused_bad = correct = with_expect = 0
    cites_total = cites_right = cited_docs_ok = scored = produced = rejected = errors = 0
    reasons: Counter = Counter()
    records = []
    for it in items:
        try:
            res = run_query(store, llm, it["question"], **settings)
        except LLMBackendError as e:  # an unreachable LLM is an error, not a refusal
            errors += 1
            records.append({"question": it["question"], "error": e.kind})
            continue
        if res.reason not in _NOT_PRODUCED:
            produced += 1
            if res.reason is not None:
                rejected += 1
                reasons[res.reason] += 1
        cited_docs = [res.hits[n - 1].chunk.doc_id for n in sorted(res.cited)]
        expected = _expected(it)
        ok = None
        if _answerable(it):
            if not res.grounded:
                refused_bad += 1
            if it.get("expect"):
                with_expect += 1
                ok = res.grounded and all(e.lower() in res.answer.lower() for e in it["expect"])
                correct += bool(ok)
            if res.grounded and expected:
                scored += 1
                cites_total += len(cited_docs)
                cites_right += sum(d in expected for d in cited_docs)
                cited_docs_ok += any(d in expected for d in cited_docs)
        elif not res.grounded:
            refused_ok += 1
        records.append({"question": it["question"], "answerable": _answerable(it),
                        "grounded": res.grounded, "reason": res.reason, "correct": ok,
                        "cited_docs": cited_docs, "answer": res.answer})
    out = {
        "mode": "llm" if getattr(llm, "enabled", False) else "extractive",
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "correct_refusal_rate": _rate(refused_ok, len(unanswerable)),
        "incorrect_refusal_rate": _rate(refused_bad, len(answerable)),
        "answer_correct_rate": _rate(correct, with_expect),
        "citation_precision": _rate(cites_right, cites_total),
        "citation_coverage": _rate(cited_docs_ok, scored),
        "unsupported_answer_rate": _rate(rejected, produced),
        "rejected_by_citation_check": dict(sorted(reasons.items())),
        "errors": errors,
    }
    if details:
        out["items"] = records
    return out


def load_dir(store: Store, path: Path) -> None:
    for p in sorted(path.glob("*.md")) + sorted(path.glob("*.txt")):
        store.add(p.name, p.read_text(encoding="utf-8"))


def load_items(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs_dir", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("-k", type=int, default=3, help="retrieval depth for hit@k and MRR (default 3)")
    ap.add_argument("--answers", action="store_true", help="also measure answers, refusals and citations")
    ap.add_argument("--details", action="store_true", help="with --answers, list every question's outcome")
    ap.add_argument("--min-coverage", type=float, default=0.0,
                    help="with --answers, the min_coverage refusal gate to evaluate (default 0 = off)")
    a = ap.parse_args()
    store = Store()
    load_dir(store, a.docs_dir)
    items = load_items(a.questions)
    report = evaluate(store, items, a.k)
    if a.answers:
        report["answers"] = evaluate_answers(store, items, details=a.details, min_coverage=a.min_coverage)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
