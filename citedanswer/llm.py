"""Answer generation. Works with any OpenAI-compatible /chat/completions endpoint, or with no LLM at all."""
from __future__ import annotations

import os
import re

import httpx

from .store import Hit
from .text import split_sentences, tokenize

NO_ANSWER = "I could not find this in the provided documents."

SYSTEM = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite passages inline like [1] or [2]. "
    f"If the context does not contain the answer, reply exactly: {NO_ANSWER}"
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i}] ({h.chunk.chunk_id}) {h.chunk.text}" for i, h in enumerate(hits, 1))
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 2,
                      min_rel: float = 0.6) -> str:
    """No-LLM fallback: the sentences that best overlap the question, tagged with their source.

    How sentences are chosen:

    - overlap is weighted by how rare a query term is across the retrieved hits,
      so a term only one document uses counts more than one every document
      repeats;
    - a hit's weight is `max(min_rel, score / best_score)`. That is a weight,
      not a filter: a hit ranking far below the best one can still answer when
      the question matches it better, it just cannot win on volume alone;
    - for one question, sentences come from the best hit first, in the order
      they appear in that document, then from other hits only when they cover a
      term nothing chosen so far covered, so a near-miss document that repeats
      the same words is not quoted;
    - a multi-part question ("how long do refunds take and is shipping free?")
      gets one sentence per part, in the order the parts were asked, and the
      sentence budget grows to at least the number of parts so a third part is
      not dropped.
    """
    q = set(tokenize(question))
    if not q or not hits:
        return NO_ANSWER
    top = max(h.score for h in hits) or 1.0
    hit_tokens = [set(tokenize(h.chunk.text)) for h in hits]
    df = {t: sum(1 for toks in hit_tokens if t in toks) for t in q}

    # one entry per sentence that shares a term with the question
    cands = []
    for n, h in enumerate(hits, 1):
        for pos, s in enumerate(split_sentences(h.chunk.text)):
            st = set(tokenize(s))
            if st & q:
                cands.append((h, n, pos, s, st))
    if not cands:
        return NO_ANSWER

    def score(h: Hit, matched: set) -> float:
        weight = max(min_rel, h.score / top)
        return weight * sum(1.0 / max(1, df[t]) for t in matched)

    parts = _question_parts(question)
    # (part index, citation number, sentence position in its document, text)
    chosen: list = []
    if len(parts) > 1:
        limit = max(max_sentences, len(parts))
        used: set = set()
        for pi, part in enumerate(parts):
            best = None
            for h, n, pos, s, st in cands:
                matched = st & part
                if not matched or (n, pos) in used:
                    continue
                sc = score(h, matched)
                if best is None or sc > best[0]:
                    best = (sc, n, pos, s)
            if best is not None and len(chosen) < limit:
                chosen.append((pi, best[1], best[2], best[3]))
                used.add((best[1], best[2]))
    else:
        ranked = sorted(
            ((score(h, st & q), -n, pos, n, s, st & q) for h, n, pos, s, st in cands),
            reverse=True,
        )
        best_n = ranked[0][3]
        covered: set = set()
        # the best hit's sentences first, in document order
        for _sc, _neg_n, pos, n, s, matched in sorted(
            (r for r in ranked if r[3] == best_n), key=lambda r: r[2]
        ):
            if len(chosen) >= max_sentences:
                break
            chosen.append((0, n, pos, s))
            covered |= matched
        # then other hits, only when they add something new
        for _sc, _neg_n, pos, n, s, matched in ranked:
            if len(chosen) >= max_sentences:
                break
            if n == best_n or not matched - covered:
                continue
            chosen.append((0, n, pos, s))
            covered |= matched
    if not chosen:
        return NO_ANSWER
    chosen.sort(key=lambda c: (c[0], c[1], c[2]))  # question order, then document order
    return " ".join(f"{s} [{n}]" for _pi, n, _pos, s in chosen)


# words that make a stretch of text read as a clause rather than a noun phrase
_CLAUSE_MARKERS = frozenset(
    "is are was were do does did can could will would should may might must "
    "has have had how what when where why who which".split()
)


def _looks_like_clause(text: str) -> bool:
    words = set(re.findall(r"[a-z0-9']+", text.lower()))
    return bool(words & _CLAUSE_MARKERS) or len(words) >= 4


def _question_parts(question: str) -> list:
    """Split a question into its parts.

    "?" and ";" always split. " and " splits only when both sides read as
    clauses, so "how long do refunds take and is shipping free?" becomes two
    parts while "refunds and returns policy" and "what are the refund and
    return rules?" stay one question.
    """
    out: list = []
    for chunk in re.split(r"[?;]", question):
        if not chunk.strip():
            continue
        for pattern in (r",\s*|\s+and\s+", r"\s+and\s+"):
            bits = [b for b in re.split(pattern, chunk, flags=re.I) if b.strip()]
            if len(bits) > 1 and all(_looks_like_clause(b) for b in bits):
                out.extend(bits)
                break
        else:
            out.append(chunk)
    parts = [set(tokenize(p)) for p in out]
    parts = [p for p in parts if p]
    return parts or [set(tokenize(question))]


def _env(name: str) -> "str | None":
    """Read CITEDANSWER_<name>, falling back to the pre-rename GROUNDEDRAG_<name>."""
    return os.getenv("CITEDANSWER_" + name) or os.getenv("GROUNDEDRAG_" + name)


class LLM:
    def __init__(self, base_url: str | None, api_key: str | None, model: str | None, timeout: float = 60):
        self.base_url, self.api_key, self.model, self.timeout = base_url, api_key, model, timeout

    @classmethod
    def from_env(cls) -> "LLM":
        return cls(
            _env("LLM_BASE_URL"),
            _env("LLM_API_KEY"),
            _env("LLM_MODEL"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)

    def answer(self, question: str, hits: list[Hit], min_rel: float = 0.6) -> str:
        if not self.enabled:
            return extractive_answer(question, hits, min_rel=min_rel)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = httpx.post(
            self.base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            timeout=self.timeout,
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": build_prompt(question, hits)},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
