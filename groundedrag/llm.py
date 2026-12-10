"""Answer generation. Works with any OpenAI-compatible /chat/completions endpoint, or with no LLM at all."""
import os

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

    Two guards keep a near-miss document from answering:
    - a hit scoring below `min_rel` of the best hit is skipped for the answer.
      It still appears in `sources`, so the reader sees the context, but the
      answer is not built from it.
    - overlap is weighted by how rare each query term is across the retrieved
      hits, so a term only one document uses counts more than one every
      document repeats.
    """
    q = set(tokenize(question))
    if not q or not hits:
        return NO_ANSWER
    top = max(h.score for h in hits) or 1.0
    hit_tokens = [set(tokenize(h.chunk.text)) for h in hits]
    df = {t: sum(1 for toks in hit_tokens if t in toks) for t in q}
    cands = []
    for n, h in enumerate(hits, 1):
        if h.score < min_rel * top:
            continue
        for s in split_sentences(h.chunk.text):
            matched = q & set(tokenize(s))
            if matched:
                overlap = sum(1.0 / max(1, df[t]) for t in matched)
                cands.append((overlap, -n, s, n))
    if not cands:
        return NO_ANSWER
    cands.sort(reverse=True)
    return " ".join(f"{s} [{n}]" for _, _, s, n in cands[:max_sentences])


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

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not self.enabled:
            return extractive_answer(question, hits)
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
