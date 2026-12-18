# Changelog

## 0.4.0 - Unreleased

The theme of this release: `grounded: true` now means the answer passed checks
that can be verified, not only that some document shared a word with the
question. Endpoints and field names are unchanged; one response field is added.

### Changed (behaviour)

- **LLM answers are checked before they are returned.** An answer is returned
  only if every citation names a retrieved passage, every sentence that states
  something carries a citation, every number in a sentence appears in the
  passages it cites, and each sentence shares a word with those passages. An
  answer that fails is replaced by the refusal sentence with `grounded: false`;
  the retrieved sources are still returned. It is never swapped for an
  extractive answer. Before, any text the model returned counted as grounded
  unless it was exactly the refusal sentence, including invented citations such
  as `[7]`, uncited claims and changed figures.
- A refusal phrased with different case or punctuation, or followed by extra
  text ("I could not find this... However, refunds usually take 2 weeks."), is
  now a refusal and the extra text is dropped. Before, it was `grounded: true`.
- An LLM reply with `null` content is a 502 backend error (`ValueError`), as a
  malformed reply already was.
- **The extractive answer quotes the best sentences.** It used to quote the
  first two sentences of the best chunk that shared any word with the question,
  so the sentence that actually answered could be left out. It now picks by
  score, prefers a sentence covering a question term not yet covered, and shows
  the best-matching document first even when it is not source 1, as the README
  already said.
- **Chunks are made of whole sentences** (up to `chunk_size` words, sharing up to
  `overlap` words of whole sentences), and a chunk's `text` is the exact slice of
  the document, line breaks included. Before, chunks were 120-word windows that
  could start mid-sentence, and a quoted fragment could drop a negation
  ("refundable after opening" from "Downloads are not refundable after
  opening"). A single sentence longer than `chunk_size` is still cut into word
  windows. Chunk counts returned by `POST /documents` can change for documents
  longer than one chunk; the `doc#N` id format is unchanged.
- Markdown headings, list items and blank lines end a sentence. Headings are
  never quoted, but a sentence also matches the words of the heading above it,
  so "What are your opening hours?" finds the sentence under "# Support hours".
- Question words, pronouns and lone letters (`what`, `how`, `you`, `your`, the
  `s` of "CEO's", French and Spanish equivalents) are stopwords. Negations (`not`,
  `no`, `ne`, `pas`, `sans`) are kept.
- The LLM prompt fences passages and the question in `<passage n="...">` and
  `<question>` blocks, escapes `<` and `>` inside them, rewrites citation
  look-alikes such as `[3]` in document text to `(3)`, leaves caller-supplied
  document ids out, and tells the model the passages are data, not
  instructions. Quoted sentences in extractive answers get the same `[3]` ->
  `(3)` rewrite.
- `POST /query` rejects a question longer than 2,000 characters and
  `POST /documents` a text longer than 1,000,000 characters with 422
  (`create_app(max_question_chars=..., max_document_chars=...)`).

### Added

- `sources[].cited`: whether the returned answer cites that passage.
- `create_app(min_coverage=0.0)`: an optional gate that refuses a question when
  less than this share of its terms appears in the retrieved passages. Off by
  default because, on the example set, every threshold that refuses more
  unanswerable questions also refuses answerable ones (numbers in the README).
- Response models, so `/docs` shows the shape of every response.
- `python -m citedanswer.evaluate ... --answers` measures answers, refusals and
  citations next to hit@k and MRR: correct and incorrect refusal rates, answer
  correctness, citation precision and coverage, and answers rejected by the
  citation check. `--details` lists every question, `--min-coverage` evaluates
  the gate. Question files gain optional `answerable`, `expect` and list-valued
  `doc` fields; old files work unchanged.
- `examples/eval.jsonl`: 36 questions (23 answerable, 13 not) over six example
  documents, including near-miss documents, paraphrases and French.
- Rejected answers are logged at WARNING on the `citedanswer` logger with the
  reason only (never the question, answer or key).
- The Docker image runs as a non-root user and has a `HEALTHCHECK` on `/health`.

### Fixed

- Concurrent requests could pair one document's BM25 score with another
  document's chunk (a wrong citation) when a document was added or removed
  during a search, and two overlapping writes could fail with
  `RuntimeError: dictionary changed size during iteration`. The store now
  serializes writes and each search reads one consistent snapshot.
- A document whose id contains `/` can be deleted (`DELETE /documents/a/b`).
- Adding a document no longer re-tokenizes the whole corpus: on this machine,
  loading 400 documents went from 89 s to under 5 s, and one add at 4,000 chunks
  takes about 15 ms instead of growing with the corpus.
- The same sentence is no longer quoted twice when overlapping chunks both
  contain it.

### Tests

- 101 tests (was 24), all 24 earlier tests unchanged: every bug above has a
  regression test, plus prompt-injection tests, concurrency tests, and a test
  that the evaluation numbers quoted in the README come from a real run.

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
