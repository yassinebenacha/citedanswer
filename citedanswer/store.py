from __future__ import annotations

from dataclasses import dataclass

from .bm25 import BM25
from .chunking import Chunk, chunk_text


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Store:
    """In-memory document store with BM25 retrieval."""

    def __init__(self, chunk_size: int = 120, overlap: int = 30):
        self.chunk_size, self.overlap = chunk_size, overlap
        self.docs: dict[str, str] = {}
        self._chunks: list[Chunk] = []
        self._index: BM25 | None = None

    def add(self, doc_id: str, text: str) -> int:
        self.docs[doc_id] = text
        self._rebuild()
        return sum(1 for c in self._chunks if c.doc_id == doc_id)

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        del self.docs[doc_id]
        self._rebuild()
        return True

    def _rebuild(self) -> None:
        self._chunks = [
            c for d, t in self.docs.items() for c in chunk_text(d, t, self.chunk_size, self.overlap)
        ]
        self._index = BM25([c.text for c in self._chunks]) if self._chunks else None

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if not self._index:
            return []
        scored = sorted(zip(self._index.scores(query), self._chunks), key=lambda x: -x[0])
        return [Hit(c, s) for s, c in scored[:k] if s > 0]
