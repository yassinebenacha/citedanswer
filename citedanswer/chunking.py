from __future__ import annotations

from dataclasses import dataclass
from typing import List, NamedTuple, Optional

from .text import sentence_spans


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    position: int


class _Unit(NamedTuple):
    start: int            # offsets in the document; unused when `text` is set
    end: int
    words: int
    text: Optional[str]   # set only for a window cut out of an over-long sentence


def _windows(words: list, size: int, overlap: int):
    step = size - overlap
    for start in range(0, len(words), step):
        yield words[start:start + size]
        if start + size >= len(words):
            break


def _pack(units: List[_Unit], size: int, overlap: int) -> List[List[_Unit]]:
    """Group whole sentences into chunks of at most `size` words.

    Consecutive chunks share trailing sentences worth at most `overlap` words,
    as long as the next sentence still fits. A window of an over-long sentence
    is a chunk on its own.
    """
    groups: List[List[_Unit]] = []
    start, n = 0, len(units)
    while start < n:
        if units[start].text is not None:
            groups.append([units[start]])
            start += 1
            continue
        end, words = start, 0
        while end < n and units[end].text is None and words + units[end].words <= size:
            words += units[end].words
            end += 1
        groups.append(units[start:end])
        if end >= n:
            break
        back = end
        nxt = units[end]
        if nxt.text is None:
            shared = 0
            while (back - 1 > start and shared + units[back - 1].words <= overlap
                   and shared + units[back - 1].words + nxt.words <= size):
                shared += units[back - 1].words
                back -= 1
        start = back
    return groups


def chunk_text(doc_id: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split text into chunks of whole sentences, at most `size` words each.

    Consecutive chunks share up to `overlap` words of whole sentences. A chunk's
    text is the exact slice of the document it covers, so no chunk starts or ends
    in the middle of a sentence. The one exception is a single sentence longer than
    `size` words: it is cut into windows of `size` words sharing `overlap` words.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    units: List[_Unit] = []
    for a, b in sentence_spans(text):
        words = text[a:b].split()
        if len(words) <= size:
            units.append(_Unit(a, b, len(words), None))
        else:
            units.extend(_Unit(a, b, len(w), " ".join(w)) for w in _windows(words, size, overlap))
    chunks = []
    for i, group in enumerate(_pack(units, size, overlap)):
        body = group[0].text if group[0].text is not None else text[group[0].start:group[-1].end]
        chunks.append(Chunk(doc_id, f"{doc_id}#{i}", body, i))
    return chunks
