from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    position: int


def chunk_text(doc_id: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split text into word windows of `size` words with `overlap` words shared."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        chunks.append(Chunk(doc_id, f"{doc_id}#{i}", " ".join(window), i))
        if start + size >= len(words):
            break
    return chunks
