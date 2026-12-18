from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .bm25 import BM25
from .chunking import Chunk, chunk_text
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Store:
    """In-memory document store with BM25 retrieval.

    Safe to share between threads (FastAPI runs request handlers in a thread
    pool): writes are serialized, and each search reads one immutable snapshot of
    chunks and index, so a score is never paired with another document's chunk.
    Adding a document chunks and tokenizes only that document; the index is
    rebuilt from cached term counts.
    """

    def __init__(self, chunk_size: int = 120, overlap: int = 30):
        self.chunk_size, self.overlap = chunk_size, overlap
        self.docs: Dict[str, str] = {}
        self._doc_chunks: Dict[str, List[Tuple[Chunk, Counter]]] = {}
        self._lock = threading.Lock()
        self._snapshot: Tuple[Tuple[Chunk, ...], Optional[BM25]] = ((), None)

    def add(self, doc_id: str, text: str) -> int:
        """Add a document, replacing any document with the same id. Returns its chunk count."""
        entries = [(c, Counter(tokenize(c.text)))
                   for c in chunk_text(doc_id, text, self.chunk_size, self.overlap)]
        with self._lock:
            self.docs[doc_id] = text
            self._doc_chunks[doc_id] = entries
            self._publish()
        return len(entries)

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            del self.docs[doc_id]
            del self._doc_chunks[doc_id]
            self._publish()
            return True

    def _publish(self) -> None:
        """Build a new snapshot from the cached chunks. Caller holds the lock."""
        entries = [e for doc in self._doc_chunks.values() for e in doc]
        index = BM25.from_term_freqs([tf for _c, tf in entries]) if entries else None
        self._snapshot = (tuple(c for c, _tf in entries), index)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        chunks, index = self._snapshot  # one read: chunks and index always match
        if index is None:
            return []
        scored = sorted(zip(index.scores(query), chunks), key=lambda x: -x[0])
        return [Hit(c, s) for s, c in scored[:k] if s > 0]
