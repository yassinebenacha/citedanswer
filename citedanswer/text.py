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
    # question words and pronouns: they say how a question is asked, not what it is
    # about. Negations (not, no, ne, pas, sans) are kept on purpose.
    "what which who whom whose when where why how i me my mine you your yours we us our ours "
    "he him his she her hers they them their theirs this these those there here am been being "
    "if than then so about any some much many also just very "
    "le la les un une des du de et en est que qui dans pour sur au aux ce cette ou "
    "je tu il elle nous vous ils elles mon ma mes ton ta tes son sa ses notre nos votre vos "
    "leur leurs quel quelle quels quelles quand comment pourquoi combien "
    "ai avez avons ont sont suis etes etre avoir peut peux pouvez "
    "el los las y es por con para "
    "yo ella ellos ellas mi mis su sus nuestro nuestra cual cuales cuando donde como cuanto "
    "del al lo una unos unas se soy eres esta estan ser estar puedo puede".split()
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
    """Normalized, light-stemmed terms of `s`, without stopwords or lone letters.

    A lone letter is the "s" of "CEO's", the "l" of "l'eau" or the "e" of "e-book";
    a lone digit ("5 days") is kept.
    """
    return [_stem(t) for t in _TOKEN.findall(normalize(s))
            if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


# a line that starts its own block: Markdown heading, list item or quote
_BLOCK_START = re.compile(r"[ \t]*(?:#{1,6}[ \t]|[-*+\u2022][ \t]|\d{1,3}[.)][ \t]|>)")
_HEADING = re.compile(r"[ \t]*#{1,6}[ \t]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def is_heading(s: str) -> bool:
    """A Markdown heading line ("# Shipping") labels text; it states nothing."""
    return bool(_HEADING.match(s))


def sentence_spans(s: str) -> list[tuple[int, int]]:
    """(start, end) offsets of each sentence in `s`.

    A sentence ends at ".", "!" or "?" followed by whitespace, at a blank line,
    and at the end of a Markdown heading, list item or quote line. A single line
    break inside a paragraph does not end one, so hard-wrapped text keeps its
    sentences whole.
    """
    blocks: list = []
    start = end = None
    prev_heading = False
    pos = 0
    for line in s.splitlines(keepends=True):
        line_start, pos = pos, pos + len(line)
        content = line.rstrip("\r\n")
        if not content.strip():
            if start is not None:
                blocks.append((start, end))
            start, prev_heading = None, False
            continue
        if start is None or prev_heading or _BLOCK_START.match(content):
            if start is not None:
                blocks.append((start, end))
            start = line_start
        end = line_start + len(content)
        prev_heading = bool(_HEADING.match(content))
    if start is not None:
        blocks.append((start, end))
    spans = []
    for b_start, b_end in blocks:
        cur = b_start
        for m in _SENTENCE_END.finditer(s, b_start, b_end):
            spans.append((cur, m.start()))
            cur = m.end()
        spans.append((cur, b_end))
    out = []
    for a, b in spans:
        while a < b and s[a].isspace():
            a += 1
        while b > a and s[b - 1].isspace():
            b -= 1
        if a < b:
            out.append((a, b))
    return out


def split_sentences(s: str) -> list[str]:
    """The sentences of `s` (see sentence_spans), each with its whitespace collapsed."""
    return [" ".join(s[a:b].split()) for a, b in sentence_spans(s)]
