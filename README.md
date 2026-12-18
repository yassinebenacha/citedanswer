# citedanswer

[![tests](https://github.com/yassinebenacha/citedanswer/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinebenacha/citedanswer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/citedanswer)](https://pypi.org/project/citedanswer/)
[![Python versions](https://img.shields.io/pypi/pyversions/citedanswer)](https://pypi.org/project/citedanswer/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small FastAPI service that answers questions **only from documents you give it**, cites the passages it used, and says "I could not find this in the provided documents." instead of guessing.

Pure-Python BM25 retrieval, an in-memory store, three runtime dependencies (FastAPI, httpx, uvicorn). No vector database, no GPU, no API key required. Without an LLM it answers by quoting the best matching sentences; with any OpenAI-compatible endpoint it writes the answer, and citedanswer checks the citations before returning it.

## The problem

Retrieval systems often answer confidently with things the documents never said, and "cite your sources" in a prompt does not make the citations true. citedanswer is a readable baseline for teams (shops, clinics, NGOs) that want a "chat with our docs" endpoint where a wrong answer is worse than no answer: every returned answer must pass checks that can be verified against the retrieved passages, and anything that fails becomes a refusal.

## What it does

- `POST /documents` adds a text document, split into chunks of whole sentences.
- `POST /query` returns an answer, `grounded: true|false`, and the retrieved passages with a `cited` flag on each.
- Refuses when nothing relevant is retrieved, when the model declines, and when an answer fails the citation check.
- Checks every answer the same way, extractive or LLM-written: citations must point at retrieved passages, every statement needs one, and figures must appear in the cited passage.
- Ships an evaluation CLI that measures retrieval (hit@k, MRR) and answers (refusals, correctness, citations), so a change is measured instead of guessed.

## What it does not do

- It does not understand meaning. Retrieval is lexical, and the citation check compares words and numbers, so it cannot prove that a passage really supports a paraphrased claim (see [How citations are checked](#how-citations-are-checked)).
- It does not judge whether a document is true. A document that says something false is cited faithfully.
- It does not persist documents, authenticate callers or rate-limit requests.
- It does not read PDF or DOCX; it takes plain text (Markdown headings and lists are understood).

## Install

```bash
pip install citedanswer
```

Python 3.9 or newer. The distribution, the import and the repository are all `citedanswer` (the old name, `groundedrag`, belongs to an unrelated PyPI project).

## Quick start

```bash
git clone https://github.com/yassinebenacha/citedanswer
cd citedanswer
pip install -e ".[dev]"
pytest -q
uvicorn citedanswer.api:app --reload
```

In another terminal:

```bash
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"id":"shipping","text":"Standard shipping takes 2 to 4 days. Orders above 500 DH ship free."}'
# {"id":"shipping","chunks":1}

curl -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"Is shipping free?"}'
```

```json
{
  "answer": "Standard shipping takes 2 to 4 days. [1] Orders above 500 DH ship free. [1]",
  "grounded": true,
  "sources": [
    {
      "n": 1,
      "chunk_id": "shipping#0",
      "doc_id": "shipping",
      "score": 1.357,
      "text": "Standard shipping takes 2 to 4 days. Orders above 500 DH ship free.",
      "cited": true
    }
  ]
}
```

```bash
curl -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"What is the capital of Peru?"}'
# {"answer":"I could not find this in the provided documents.","grounded":false,"sources":[]}
```

Interactive API docs, with every request and response schema, are at `http://localhost:8000/docs`.

## Use from Python

```python
from citedanswer.api import create_app
from citedanswer.store import Store

app = create_app(Store(), min_coverage=0.0, max_question_chars=2_000)
```

Serve it with any ASGI server (`uvicorn module:app`). `citedanswer.api:app` is the same app built with defaults and the environment's LLM settings.

## Configuration

Optional LLM, any OpenAI-compatible `/chat/completions` server (OpenAI, Groq, Ollama, vLLM, ...):

| Variable | Meaning |
|---|---|
| `CITEDANSWER_LLM_BASE_URL` | Base URL, e.g. `https://api.groq.com/openai/v1` |
| `CITEDANSWER_LLM_MODEL` | Model name. The LLM is used only when this and the base URL are set |
| `CITEDANSWER_LLM_API_KEY` | Sent as `Authorization: Bearer ...` when set. Never commit it |

The pre-rename names (`GROUNDEDRAG_LLM_BASE_URL` and friends) still work as a fallback. `GET /health` reports whether an LLM is configured.

`create_app` options:

| Option | Default | Meaning |
|---|---|---|
| `min_rel_score` | `0.3` | Keep retrieved passages scoring at least this fraction of the best one |
| `answer_band` | `0.6` | Extractive mode: weight floor for lower-ranked passages when picking sentences (a weight, not a filter) |
| `min_coverage` | `0.0` (off) | Refuse when less than this share of the question's terms appears in the retrieved passages. See the [measured trade-off](#measure) before turning it on |
| `max_question_chars` | `2000` | Longer questions get 422 |
| `max_document_chars` | `1000000` | Longer documents get 422. This does not limit the HTTP body: set a body size limit in your proxy |

`Store(chunk_size=120, overlap=30)` sets the chunk size in words and how many words of whole sentences neighbouring chunks share.

## API

| Method and path | Body | Returns |
|---|---|---|
| `GET /health` | | `{"status": "ok", "documents": 1, "llm": false}` |
| `POST /documents` | `{"id": "...", "text": "..."}` (id up to 200 characters) | `{"id": "...", "chunks": 1}`. An existing id is replaced |
| `DELETE /documents/{id}` | | `{"deleted": "..."}`, or 404. Ids may contain `/` |
| `POST /query` | `{"question": "...", "k": 4}` (`k` from 1 to 20 passages) | see below |

`POST /query` returns:

- `answer`: the answer with citations like `[1]`, or exactly `I could not find this in the provided documents.`
- `grounded`: `true` only when the answer passed the citation check.
- `sources`: the passages retrieved for the question, best first. `n` is the number used in citations, `text` is the passage verbatim, `score` its BM25 score, and `cited` whether the returned answer cites it. Passages can be retrieved without being cited.

Errors: 422 for invalid or oversized input, 502 `LLM backend error: <ExceptionType>` when the LLM cannot be reached or replies without text. The 502 never falls back to another answer.

## How citations are checked

Every answer, whether written by the LLM or quoted by the extractive mode, goes through the same check before it is returned. It passes only if:

1. it is not empty and is not the refusal sentence (any case or punctuation, with or without text after it);
2. every citation (`[2]`, `[1][3]`, `[1, 3]`) names a passage that was retrieved for this question;
3. every sentence that states something carries at least one citation;
4. every number in a sentence appears in the passages that sentence cites (`60 days` cannot cite a passage that says `5 days`);
5. every sentence shares at least one word, after stopwords, with the passages it cites.

If any rule fails, the response is the refusal sentence with `grounded: false`; the retrieved sources are still listed, none marked `cited`. The rejected answer is not returned and not replaced by an extractive answer. The reason (for example `unknown_citation`) is logged at WARNING on the `citedanswer` logger, without the question, the answer or any key.

The LLM is also told to treat passages as data, not instructions. Passages and the question are fenced in `<passage>` and `<question>` blocks with `<` and `>` escaped, citation look-alikes inside documents (`[3]`) are rewritten to `(3)`, and caller-supplied document ids are kept out of the prompt.

What the check cannot catch: a sentence that uses words from the cited passage but says something it does not ("Refunds are paid in cash [1]" passes when passage 1 is about refunds), and a model that obeys an instruction hidden in a document while still citing that document correctly. Read the cited passages for anything that matters.

## When it refuses

The answer is the refusal sentence with `grounded: false` when:

- no passage shares a term with the question (`sources` is empty);
- with `min_coverage` set, too few of the question's terms appear in the retrieved passages;
- the extractive mode finds no sentence sharing a term with the question, or the LLM replies with the refusal sentence;
- the answer fails the citation check.

Retrieval is lexical, so a question sharing one distinctive word with a document can still get an answer that does not address it: on the example set, "Do you ship to the moon?" gets "Orders above 500 DH ship free. [1]". The answer is a real, correctly cited quote, but `grounded: true` means "verified against the passages", not "the question was fully answered".

## Docker

```bash
docker build -t citedanswer .
docker run -p 8000:8000 citedanswer
# with an LLM:
docker run -p 8000:8000 -e CITEDANSWER_LLM_BASE_URL=... -e CITEDANSWER_LLM_MODEL=... \
  -e CITEDANSWER_LLM_API_KEY=... citedanswer
```

The image runs as a non-root user and has a `HEALTHCHECK` on `/health`. CI builds the image and queries the running container on every push.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
pytest -q --cov=citedanswer --cov-report=term-missing
```

CI runs the suite on Python 3.9 to 3.13, once more on Python 3.9 with the oldest dependency versions `pyproject.toml` allows, and builds and smoke-tests the Docker image.

## Measure

```bash
python -m citedanswer.evaluate examples/docs examples/eval.jsonl -k 3 --answers
```

`examples/eval.jsonl` has 36 questions over six small documents: 23 answerable (one cross-lingual, one two-part) and 13 whose answer is not in the documents. It includes near-miss documents (returns vs refunds) and French. Answers are produced exactly as `POST /query` does with its defaults; the mode is the LLM when `CITEDANSWER_LLM_*` is set, extractive otherwise. These are extractive-mode results:

| Metric | 0.3.0 | 0.4.0 | 0.4.0, `min_coverage=0.5` |
|---|---|---|---|
| Retrieval hit@3 / MRR | 0.957 / 0.935 | 0.957 / 0.935 | same |
| Answer correct (grounded and contains the expected text) | 0.696 | 0.826 | 0.783 |
| Correct refusals (unanswerable questions refused) | 0.385 | 0.462 | 0.615 |
| Incorrect refusals (answerable questions refused) | 0.043 | 0.043 | 0.087 |
| Citation precision (citations pointing at an expected document) | 0.913 | 0.913 | |
| Citation coverage (grounded answers citing an expected document) | 0.955 | 0.955 | |
| Answers rejected by the citation check | n/a | 0.0 | |

What this shows: the extractive answers now quote the right sentence more often, and fewer unanswerable questions get an answer, but more than half of them still do, because one shared word is enough to retrieve a passage. `min_coverage` trades answerable questions for unanswerable ones (at 0.5: two more correct refusals, one more wrong one; at 0.6, 9 of 23 answerable questions are refused), which is why it is off by default. The rejection rate is 0 in extractive mode because quoted sentences are verifiable by construction; run with an LLM configured to measure how often a model's answers get rejected.

The remaining misses are lexical: "delivery ... in Morocco" retrieves the payments page, "internationally" does not match "International", an English question about a French document finds nothing, and in "How long do refunds take and is shipping free?" the shipping half quotes the wrong shipping sentence ("ship" does not match "shipping"). The set is small and was written for this project, so treat the numbers as a regression baseline, not a benchmark. Write questions for your own documents; `--details` lists each question's outcome.

Question files are JSON lines: `{"question": "...", "doc": "file.md"}`, optionally with `"expect": ["text the answer must contain"]`, a list of acceptable documents in `doc`, or `"answerable": false` for questions the documents cannot answer. Metric definitions are in `python -m citedanswer.evaluate --help`. The older 4-question smoke test (`examples/questions.jsonl`) now scores hit@1 0.75: the returns and payments documents added for the new set compete with it on purpose.

## Limitations

- **In memory only.** Documents are lost on restart, and each process has its own store: with `uvicorn --workers 4`, a document added through one worker is invisible to the others. Run one worker, or load the same documents in each.
- **No authentication or rate limiting.** Put it behind a gateway before exposing it, and set a request body size limit there.
- **Lexical retrieval.** BM25 misses paraphrases that share no word with the document ("delivery" vs "shipping"); a light plural rule maps "refunds" to "refund", nothing more. Accents are ignored and English, French and Spanish stopwords are removed; other languages work only as far as whitespace-separated words do (Chinese or Japanese text without spaces does not).
- **Single-word matches answer.** See [When it refuses](#when-it-refuses).
- **The citation check is lexical too.** It catches invented citations, uncited statements and changed figures, not a cited sentence that misstates its passage. It also refuses some correct answers: a figure written as digits when the passage spells it out ("5" for "five"), and a model that cites once per paragraph instead of once per sentence.
- **Scale.** Adding a document rebuilds the index from cached counts: about 15 ms per add and 10 ms per query at 4,000 chunks on a laptop (synthetic text). Fine for thousands of chunks, not millions.

## Upgrading

**From 0.3.0:** no code changes are needed; endpoints and fields are the same, with a new `sources[].cited`. Behaviour changes to expect: LLM answers that fail the citation check now come back as refusals, the extractive answer may quote different sentences, chunk boundaries (and `chunks` counts for long documents) change, and over-long questions or documents get 422. See [CHANGELOG.md](CHANGELOG.md).

**From 0.2.0:** the package was renamed from `groundedrag` to `citedanswer`; change `from groundedrag.api import create_app` to `from citedanswer.api import create_app`. `GROUNDEDRAG_LLM_*` variables keep working as a fallback. The old GitHub URL redirects.

**From 0.1.0:** `create_app(..., min_score=0.5)` became `create_app(..., min_rel_score=0.3)`: the old argument was an absolute BM25 floor, the new one is relative to the query's top score.

## Roadmap / good first issues

- Persistence (SQLite) and file upload (PDF, DOCX)
- Optional embedding retriever and hybrid ranking, if the evaluation shows a gain worth the dependency
- Streaming answers
- More stopword lists and a Darija/Arabic tokenizer

## Contributing

Bug reports, ideas and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up, run the tests and the evaluation, and open a PR.

## License

MIT, see [LICENSE](LICENSE).
