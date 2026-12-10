from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the to was were will with "
    # light verbs and auxiliaries: "how long do refunds take" should match on
    # "refund", not on "take"
    "do does did done take takes taken make makes made get gets got give gives put "
    "use uses used can could would should may might must "
    "le la les un une des du de et en est que qui dans pour sur au aux ce cette ou "
    "el los las y es por con para".split()
)


def normalize(s: str) -> str:
    """Lowercase and strip accents so 'Résumé' matches 'resume'."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def _stem(t: str) -> str:
    """Light inflection: reduce a trailing plural -s so 'refund' matches 'refunds'.

    Applied symmetrically at index and query time, so collisions only merge
    singular/plural forms of the same word. Not a full stemmer.
    """
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(s: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(normalize(s)) if t not in STOPWORDS]


def split_sentences(s: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", s.strip())
    return [p.strip() for p in parts if p.strip()]
