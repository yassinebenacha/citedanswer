# Changelog

## 0.3.0 - 2026-12-10

### Changed (breaking)

- The package is renamed from `groundedrag` to `citedanswer`, distribution and
  import alike, because PyPI already has an unrelated `groundedrag` (a RAG
  citation verifier). `from groundedrag.api import create_app` becomes
  `from citedanswer.api import create_app`; `python -m groundedrag.evaluate`
  becomes `python -m citedanswer.evaluate`. The GitHub repository was renamed
  from `groundedrag` to `citedanswer` as well; old URLs redirect.
- Environment variables are now `CITEDANSWER_LLM_BASE_URL`,
  `CITEDANSWER_LLM_API_KEY` and `CITEDANSWER_LLM_MODEL`. The old
  `GROUNDEDRAG_LLM_*` names still work as a fallback, so an existing deployment
  keeps running.
- The FastAPI app title is `citedanswer`.

### Added

- Packaging metadata: `[project.urls]` (repository, issues, changelog), Python
  3.9 to 3.13 classifiers, and PEP 639 `license = "MIT"` with `license-files`
  instead of the deprecated table. `requires-python` is `>=3.9`, and every
  module carries `from __future__ import annotations`.
- A test that the old `GROUNDEDRAG_LLM_*` names still configure the LLM.

## 0.2.0

### Changed (breaking, for code that embeds the app)

- `create_app(..., min_score=0.5)` is now `create_app(..., min_rel_score=0.3)`.
  The old argument was an **absolute** BM25 floor; the new one is **relative**
  to the query's top score. Both the name and the meaning changed, so a caller
  passing `min_score=` gets a `TypeError` instead of silently keeping the old
  behaviour. Nothing else in the app's public shape changed.
  Why: BM25 scores scale with corpus size, so a fixed 0.5 refused correct
  answers on small corpora (a one-document corpus scores 0.2877 for a word it
  contains). Relative cutoffs behave the same at any corpus size, and a query
  sharing no token with any chunk still scores 0 and is refused.

### Fixed

- A correct answer is no longer refused on small corpora (the floor above).
- `tokenize` applies a light plural pass, so "refund" matches "refunds" in both
  the index and the query. It is not a stemmer.

- The extractive (no-LLM) answer changed shape:
  - sentences from the best-matching document come first, in document order,
    and a second sentence from that document is kept when it shares a term with
    the question;
  - other documents contribute only when they cover part of the question
    nothing quoted yet covers;
  - a multi-part question (split on "?", ";" and on "and"/commas between
    clauses) gets one sentence per part, and the sentence budget grows to the
    number of parts, so "how long do refunds take and is shipping free?"
    answers both halves and a third part is not dropped. "refunds and returns
    policy" stays one question.
- `create_app(..., answer_band=0.6)` is a new, documented knob. It is a floor on
  a hit's *weight* when the answer sentences are scored, not a filter: a hit
  ranking well below the best one can still answer on its own when the question
  matches it better, which is why the README no longer claims near-miss
  documents cannot answer. `min_rel_score` is the knob that removes hits, and
  only hits above it reach the response at all.
- Light verbs and auxiliaries (`do`, `take`, `make`, `get`, ...) are stopwords
  now, so "how long do refunds take" matches on "refund" rather than "take".

### Tests

- 22 tests (was 10): single-document corpus answers, singular query against a
  plural document, document order inside one hit, one-topic "and" questions not
  split, a second sentence from the same hit kept, two- and three-part questions
  answered end to end (direct and through the API), a below-band hit answering
  when it matches better, and `answer_band` reaching the answer path from
  `create_app`.

## 0.1.0

- Initial release: FastAPI service over BM25 with citations, extractive
  fallback, optional OpenAI-compatible LLM, eval CLI (hit@k, MRR), Dockerfile.
