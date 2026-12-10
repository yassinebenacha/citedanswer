"""Answer generation. Works with any OpenAI-compatible /chat/completions endpoint, or with no LLM at all."""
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

    Sentences are chosen for coverage, not just for rank:

    - overlap is weighted by how rare a query term is across the retrieved hits,
      so a term only one document uses counts more than one every document
      repeats;
    - a hit's weight is its score relative to the best hit, floored at
      `min_rel`. A weaker hit cannot dominate, but it is not thrown away either:
      a multi-part question ("how long do refunds take and is shipping free?")
      still gets the second part answered from a hit that ranks well below the
      first;
    - each sentence is picked only if it covers a query term no earlier
      sentence covered, so a near-miss document that merely repeats the same
      words does not get quoted.
    """
    q = set(tokenize(question))
    if not q or not hits:
        return NO_ANSWER
    top = max(h.score for h in hits) or 1.0
    hit_tokens = [set(tokenize(h.chunk.text)) for h in hits]
    df = {t: sum(1 for toks in hit_tokens if t in toks) for t in q}

    def weight(h: Hit) -> float:
        return max(min_rel, h.score / top)

    # (score, sentence, citation number, matched terms), one entry per sentence.
    cands = []
    for n, h in enumerate(hits, 1):
        for s in split_sentences(h.chunk.text):
            st = set(tokenize(s))
            if st & q:
                cands.append((h, n, s, st))
    if not cands:
        return NO_ANSWER

    def score(h: Hit, matched: set) -> float:
        return weight(h) * sum(1.0 / max(1, df[t]) for t in matched)

    parts = _question_parts(question)
    chosen: list = []
    used: set = set()
    if len(parts) > 1:
        # A multi-part question gets one sentence per part, so "how long do
        # refunds take and is shipping free?" answers both halves even when one
        # half ranks well below the other.
        for part in parts:
            best = None
            for h, n, s, st in cands:
                matched = st & part
                if not matched or (n, s) in used:
                    continue
                sc = score(h, matched)
                if best is None or sc > best[0]:
                    best = (sc, n, s)
            if best is not None and len(chosen) < max_sentences:
                chosen.append((best[1], best[2]))
                used.add((best[1], best[2]))
    else:
        # One question: take the best sentence, then only sentences that cover a
        # term nothing chosen so far covered, so a near-miss document that
        # repeats the same words is not quoted.
        ranked = sorted(
            ((score(h, st & q), -n, n, s, st & q) for h, n, s, st in cands),
            reverse=True,
        )
        covered: set = set()
        for _sc, _neg_n, n, s, matched in ranked:
            if len(chosen) >= max_sentences:
                break
            if matched - covered:
                chosen.append((n, s))
                covered |= matched
    if not chosen:
        return NO_ANSWER
    chosen.sort()  # read in document order: [1] before [2]
    return " ".join(f"{s} [{n}]" for n, s in chosen)


def _question_parts(question: str) -> list:
    """Split a question into its parts on "and", ";" and "?"."""
    parts = [set(tokenize(p)) for p in re.split(r"\band\b|;|\?", question, flags=re.I)]
    parts = [p for p in parts if p]
    return parts or [set(tokenize(question))]


class LLM:
    def __init__(self, base_url: str | None, api_key: str | None, model: str | None, timeout: float = 60):
        self.base_url, self.api_key, self.model, self.timeout = base_url, api_key, model, timeout

    @classmethod
    def from_env(cls) -> "LLM":
        return cls(
            os.getenv("GROUNDEDRAG_LLM_BASE_URL"),
            os.getenv("GROUNDEDRAG_LLM_API_KEY"),
            os.getenv("GROUNDEDRAG_LLM_MODEL"),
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
