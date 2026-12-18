"""The query pipeline, shared by the HTTP API and the evaluation CLI."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import FrozenSet, List, Optional

from .grounding import NO_ANSWER, check_answer, question_coverage
from .store import Hit, Store

log = logging.getLogger("citedanswer")


class LLMBackendError(RuntimeError):
    """The answer backend failed: unreachable, an HTTP error, or a reply without text."""

    def __init__(self, original: BaseException):
        super().__init__(type(original).__name__)
        self.kind = type(original).__name__  # safe to show: no URL, key or body


@dataclass(frozen=True)
class QueryResult:
    answer: str
    grounded: bool
    hits: List[Hit]
    # passage numbers (1-based) that the returned answer cites
    cited: FrozenSet[int]
    # why the question was refused; None when the answer is grounded. One of:
    # no_relevant_passages, low_coverage, declined, empty_answer, unknown_citation,
    # uncited_sentence, unsupported_number, no_shared_words
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "grounded": self.grounded,
            "sources": [
                {"n": i, "chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id,
                 "score": round(h.score, 3), "text": h.chunk.text, "cited": i in self.cited}
                for i, h in enumerate(self.hits, 1)
            ],
        }


def run_query(store: Store, llm, question: str, k: int = 4,
              min_rel_score: float = 0.3, answer_band: float = 0.6,
              min_coverage: float = 0.0) -> QueryResult:
    """Retrieve, answer, and return the answer only if it passes the citation check.

    An answer that fails the check is replaced by the refusal sentence with
    grounded=False; the retrieved sources are still returned, none marked cited.
    It is never swapped for a different answer. With min_coverage > 0, a question
    whose terms are mostly absent from the retrieved passages is refused before
    any answer is generated (reason "low_coverage"). A failure of the answer
    backend raises LLMBackendError, which the API turns into 502.
    """
    all_hits = store.search(question, k)
    top = all_hits[0].score if all_hits else 0.0
    hits = [h for h in all_hits if h.score > 0 and h.score >= min_rel_score * top]
    if not hits:
        return QueryResult(NO_ANSWER, False, [], frozenset(), "no_relevant_passages")
    if min_coverage > 0 and question_coverage(question, hits) < min_coverage:
        return QueryResult(NO_ANSWER, False, hits, frozenset(), "low_coverage")
    try:
        answer = llm.answer(question, hits, min_rel=answer_band)
    except Exception as e:
        raise LLMBackendError(e) from e
    verdict = check_answer(answer, hits)
    if verdict.grounded:
        return QueryResult(answer.strip(), True, hits, verdict.cited)
    if verdict.reason not in ("declined", "empty_answer"):
        # the reason only: answers and questions can carry personal data
        log.warning("answer rejected by the citation check: %s", verdict.reason)
    return QueryResult(NO_ANSWER, False, hits, frozenset(), verdict.reason)
