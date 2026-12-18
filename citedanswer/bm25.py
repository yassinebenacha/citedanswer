from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from .text import tokenize


class BM25:
    """Okapi BM25 over a list of strings. Rebuilt from scratch on change; fine for thousands of chunks."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self._build([Counter(tokenize(t)) for t in texts], k1, b)

    @classmethod
    def from_term_freqs(cls, tfs: Iterable[Counter], k1: float = 1.5, b: float = 0.75) -> "BM25":
        """Build from per-text term counts that were already tokenized."""
        index = cls.__new__(cls)
        index._build(list(tfs), k1, b)
        return index

    def _build(self, tfs: list, k1: float, b: float) -> None:
        self.k1, self.b = k1, b
        self.tfs = tfs
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.n = len(self.tfs)
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf[t] * f * (self.k1 + 1) / denom
            out.append(s)
        return out
