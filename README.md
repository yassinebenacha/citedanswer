# citedanswer

[![tests](https://github.com/yassinebenacha/citedanswer/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinebenacha/citedanswer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/citedanswer)](https://pypi.org/project/citedanswer/)
[![Python versions](https://img.shields.io/pypi/pyversions/citedanswer)](https://pypi.org/project/citedanswer/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small FastAPI service that answers questions **only from documents you give it** and cites the passages it used. If the answer is not in the documents, it says so instead of guessing.

It is deliberately simple: pure-Python BM25 retrieval, in-memory store, no vector database, no GPU, no API key required. Plug in any OpenAI-compatible LLM endpoint when you want fluent answers; without one it falls back to an extractive answer (the best matching sentences, tagged with their source).

## Why

Many small teams (shops, clinics, NGOs) want a "chat with our docs" endpoint but not the cost or complexity of a full RAG stack. This is a readable baseline (about 300 lines) that you can run, test and extend.

## Features

- `POST /documents`: add a text document (chunked with overlap)
- `POST /query`: grounded answer + numbered sources with scores
- Refuses to answer when retrieval finds nothing relevant (`grounded: false`)
- Accent-insensitive tokenizer, with basic English/French/Spanish stopwords
- Works with any OpenAI-compatible `/chat/completions` server (OpenAI, Groq, Ollama, vLLM, ...)
- Retrieval evaluation CLI (hit@k and MRR) so you can measure changes instead of guessing
- Tests (pytest) and CI

## Install

```bash
pip install citedanswer
```

The distribution, the import and the repository are all `citedanswer`. The old
name is gone because PyPI already had an unrelated `groundedrag` (a RAG
citation verifier).

## Quick start

```bash
git clone https://github.com/yassinebenacha/citedanswer
cd citedanswer
pip install -e ".[dev]"
pytest -q
uvicorn citedanswer.api:app --reload
```

From Python:

```python
from citedanswer.api import create_app
from citedanswer.store import Store

app = create_app(Store())
```

```bash
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"id":"shipping","text":"Standard shipping takes 2 to 4 days. Orders above 500 DH ship free."}'

curl -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"Is shipping free?"}'
```

Optional LLM (any OpenAI-compatible server):

```bash
export CITEDANSWER_LLM_BASE_URL=https://api.groq.com/openai/v1
export CITEDANSWER_LLM_API_KEY=...        # never commit this
export CITEDANSWER_LLM_MODEL=<model name>
```

The pre-rename names (`GROUNDEDRAG_LLM_BASE_URL` and friends) still work as a
fallback, so an existing deployment keeps running.

Docker: `docker build -t citedanswer . && docker run -p 8000:8000 citedanswer`

## Measure retrieval

```bash
python -m citedanswer.evaluate examples/docs examples/questions.jsonl -k 1
```

The included example is a 3-document, 4-question smoke test (it scores 1.0). It proves the pipeline works, not that retrieval is good on your data. Write questions for your own documents.

## Upgrading from 0.2.0

The package was renamed from `groundedrag` to `citedanswer`. Change the import:

```python
from groundedrag.api import create_app   # before
from citedanswer.api import create_app   # now
```

`GROUNDEDRAG_LLM_*` environment variables keep working as a fallback;
`CITEDANSWER_LLM_*` is the new name. The GitHub repository was renamed too, and
the old URL redirects.

## Upgrading from 0.1.0

`create_app(..., min_score=0.5)` became `create_app(..., min_rel_score=0.3)`:
the old argument was an absolute BM25 floor, the new one is relative to the
query's top score. Code that passes `min_score=` needs a rename (and a look at
the value, since the meaning changed). See [CHANGELOG.md](CHANGELOG.md).

## Limitations (honest list)

- In-memory only: documents are lost on restart. No auth, no rate limiting. Put it behind a gateway before exposing it.
- BM25 is lexical: it will miss paraphrases that share no words with the document. A light plural pass ("refund" matches "refunds") is applied, but it is not a stemmer. Embedding-based retrieval is the natural next step.
- Relevance cutoff is relative: hits must score at least 30% of the query's top score (`min_rel_score` in `create_app`). BM25 scores scale with corpus size, so an absolute floor would refuse correct answers on tiny corpora. A query sharing no words with any chunk still scores 0 and is refused. The answer band (`answer_band`, default 0.6) is a separate knob: it weights a hit's sentences when the extractive answer is built, and does not remove hits from `sources`.
- Index is rebuilt on every document change; fine for thousands of chunks, not millions.
- Without an LLM the answer is extractive: it quotes sentences that share words with the question, weighted by how rare each query term is. Sentences from the best-matching document come first, in the order they appear in it; other documents contribute only when they cover part of the question that nothing quoted yet covers. A multi-part question gets one sentence per part, so "how long do refunds take and is shipping free?" answers both halves.
- `answer_band` (default 0.6) is a floor on how much a lower-ranked hit's sentences count, not a filter on which hits can answer. A hit that ranks well below the best one can still answer on its own when the question matches it better than the top hit does; that is the weighting working, not a bug. Hits under the 30% `min_rel_score` cutoff are not returned at all. Lexical overlap is not understanding, so read the cited passages.
- With an LLM, "cite your sources" is a prompt instruction. The model can still cite wrongly; the returned `sources` list is what was actually retrieved.

## Roadmap / good first issues

- Persistence (SQLite) and file upload (PDF, DOCX)
- Optional embedding retriever and hybrid ranking
- Streaming answers
- More stopword lists and a Darija/Arabic tokenizer

## Contributing

Bug reports, ideas and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up, run the tests and open a PR.

## License

MIT, see [LICENSE](LICENSE).
