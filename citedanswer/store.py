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
    Adding a document chunks and tokenizes only that document; term counts and
    document frequencies are kept up to date, so the new index is built without
    re-reading the rest of the corpus.
    """

    def __init__(self, chunk_size: int = 120, overlap: int = 30):
        self.chunk_size, self.overlap = chunk_size, overlap
        self.docs: Dict[str, str] = {}
        # per document: (chunk, term counts, term total) for each of its chunks
        self._doc_chunks: Dict[str, List[Tuple[Chunk, Counter, int]]] = {}
        self._df: Counter = Counter()  # chunks containing each term, whole corpus
        self._lock = threading.Lock()
        self._snapshot: Tuple[Tuple[Chunk, ...], Optional[BM25]] = ((), None)

    def add(self, doc_id: str, text: str) -> int:
        """Add a document, replacing any document with the same id. Returns its chunk count."""
        entries = []
        for c in chunk_text(doc_id, text, self.chunk_size, self.overlap):
            tf = Counter(tokenize(c.text))
            entries.append((c, tf, sum(tf.values())))
        with self._lock:
            self._forget(doc_id)
            self.docs[doc_id] = text
            self._doc_chunks[doc_id] = entries
            for _c, tf, _n in entries:
                self._df.update(tf.keys())
            self._publish()
        return len(entries)

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            self._forget(doc_id)
            del self.docs[doc_id]
            del self._doc_chunks[doc_id]
            self._publish()
            return True

    def _forget(self, doc_id: str) -> None:
        """Take a document's chunks out of the document frequencies. Caller holds the lock."""
        for _c, tf, _n in self._doc_chunks.get(doc_id, ()):
            for t in tf:
                self._df[t] -= 1
                if not self._df[t]:
                    del self._df[t]

    def _publish(self) -> None:
        """Build a new snapshot from the cached counts. Caller holds the lock."""
        entries = [e for doc in self._doc_chunks.values() for e in doc]
        index = BM25.from_term_freqs([tf for _c, tf, _n in entries],
                                     lens=[n for _c, _tf, n in entries],
                                     df=self._df) if entries else None
        self._snapshot = (tuple(c for c, _tf, _n in entries), index)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        chunks, index = self._snapshot  # one read: chunks and index always match
        if index is None:
            return []
        scored = sorted(zip(index.scores(query), chunks), key=lambda x: -x[0])
        return [Hit(c, s) for s, c in scored[:k] if s > 0]
