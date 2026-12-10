# Changelog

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

- The extractive (no-LLM) answer no longer answers with a near-miss document:
  query terms are weighted by how rare they are across the retrieved hits, a
  sentence is only added when it covers a term nothing chosen covers, and a
  two-part question gets one sentence per part, so "how long do refunds take and
  is shipping free?" answers both halves even when one half ranks far below the
  other.
- `create_app(..., answer_band=0.6)` is a new, documented knob: it is the weight
  floor for a hit when the answer sentences are picked. It does not remove hits
  from `sources`; `min_rel_score` does that, and only hits above it reach the
  response at all.
- Light verbs and auxiliaries (`do`, `take`, `make`, `get`, ...) are stopwords
  now, so "how long do refunds take" matches on "refund" rather than "take".

### Tests

- 17 tests (was 10): single-document corpus answers, singular query against a
  plural document, near-miss hit kept out of the answer, distinctive term
  ranking, a two-part question answered end to end (direct and through the
  API), and `answer_band` reaching the answer path from `create_app`.

## 0.1.0

- Initial release: FastAPI service over BM25 with citations, extractive
  fallback, optional OpenAI-compatible LLM, eval CLI (hit@k, MRR), Dockerfile.
