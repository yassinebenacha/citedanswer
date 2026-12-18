"""Decide whether an answer may be returned as grounded in the retrieved passages.

These are verifiable checks, not a proof of correctness. An answer passes only if:

- it is not empty and is not the refusal sentence (with or without extra text after it);
- every citation like [2] or [1, 3] names a passage that was actually retrieved;
- every sentence that states something carries at least one citation;
- every number in a sentence appears in the passages that sentence cites;
- every sentence shares at least one word (beyond stopwords) with the passages it cites.

The checks catch invented or out-of-range citations, uncited statements and changed
figures. They cannot tell whether a cited passage really entails a paraphrased claim:
"Refunds are paid in cash [1]" passes when passage 1 talks about refunds at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, FrozenSet, Optional, Sequence

from .text import tokenize

if TYPE_CHECKING:  # pragma: no cover
    from .store import Hit

NO_ANSWER = "I could not find this in the provided documents."

_GROUP = r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]"
CITATION = re.compile(_GROUP)
# a citation group written after the sentence's full stop: "... days. [1]"
_TRAILING_CITATIONS = re.compile(r"([.!?]+)((?:\s*" + _GROUP + r")+)")
# something in document text that would read as a citation: [3], [2, 4], [1-3]
_CITATION_LOOKALIKE = re.compile(r"\[(\s*\d+(?:\s*[,\u2013-]\s*\d+)*\s*)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LIST_MARKER = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,3}[.)])\s+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Verdict:
    grounded: bool
    # None when grounded; otherwise one of: empty_answer, declined, unknown_citation,
    # uncited_sentence, unsupported_number, no_shared_words
    reason: Optional[str]
    # passage numbers (1-based) the answer cites; empty unless grounded
    cited: FrozenSet[int]


def citation_numbers(text: str) -> list:
    """Every passage number cited in `text`, in order, repeats included."""
    return [int(x) for g in CITATION.findall(text) for x in g.strip("[] ").split(",")]


def neutralize_citations(text: str) -> str:
    """Rewrite citation look-alikes in document text, "[3]" -> "(3)".

    Quoted document text must not be mistaken for a citation, by a reader or by the
    model.
    """
    return _CITATION_LOOKALIKE.sub(lambda m: "(" + m.group(1).strip() + ")", text)


def _plain(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.casefold().replace("\u2019", "'")).split())


_REFUSAL = _plain(NO_ANSWER)


def is_refusal(text: str) -> bool:
    """True when `text` starts with the refusal sentence, whatever the case or punctuation."""
    return _plain(text).startswith(_REFUSAL)


def _numbers(text: str) -> set:
    out = set()
    for m in _NUMBER.findall(text):
        m = re.sub(r"(?<=\d),(?=\d)", "", m)       # 1,000 -> 1000
        out.add(str(int(m)) if m.isdigit() else m)  # 09 -> 9
    return out


def _claims(text: str) -> list:
    """Split an answer into sentences, keeping each citation with the sentence it follows."""
    text = _TRAILING_CITATIONS.sub(lambda m: m.group(2) + m.group(1), text)
    out = []
    for line in text.splitlines():
        line = _LIST_MARKER.sub("", line)  # "1. Refunds ..." is not a sentence "1."
        out.extend(p for p in _SENTENCE_END.split(line) if p.strip())
    return out


def question_coverage(question: str, hits: Sequence["Hit"]) -> float:
    """Share of the question's distinct terms that appear in at least one retrieved passage.

    1.0 when every term of the question is found somewhere in the passages, 0.0
    when none is (or the question has no terms after stopwords).
    """
    terms = set(tokenize(question))
    if not terms:
        return 0.0
    seen: set = set()
    for h in hits:
        seen.update(tokenize(h.chunk.text))
    return len(terms & seen) / len(terms)


def check_answer(answer: Optional[str], hits: Sequence["Hit"]) -> Verdict:
    """Check `answer` against the passages it was written from (numbered from 1)."""
    text = (answer or "").strip()
    if not text:
        return Verdict(False, "empty_answer", frozenset())
    if is_refusal(text):
        return Verdict(False, "declined", frozenset())
    cited = citation_numbers(text)
    if any(not 1 <= n <= len(hits) for n in cited):
        return Verdict(False, "unknown_citation", frozenset())
    for claim in _claims(text):
        refs = citation_numbers(claim)
        body = CITATION.sub(" ", claim)
        numbers = _numbers(body)
        words = {t for t in tokenize(body) if not t.isdigit()}
        if not words and not numbers:
            continue  # only stopwords, e.g. "It is." - nothing to check
        if not refs:
            return Verdict(False, "uncited_sentence", frozenset())
        support = " ".join(hits[n - 1].chunk.text for n in set(refs))
        if not numbers <= _numbers(support):
            return Verdict(False, "unsupported_number", frozenset())
        if words and not words & set(tokenize(support)):
            return Verdict(False, "no_shared_words", frozenset())
    if not cited:
        return Verdict(False, "uncited_sentence", frozenset())
    return Verdict(True, None, frozenset(cited))
