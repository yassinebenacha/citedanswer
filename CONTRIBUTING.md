# Contributing to citedanswer

Thanks for taking the time to help. citedanswer is meant to stay small and
readable, so the best contributions are focused: one fix or one feature per
pull request, with a test that shows it works.

## Set up

You need Python 3.9 or newer.

```bash
git clone https://github.com/yassinebenacha/citedanswer
cd citedanswer
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run the checks

```bash
pytest -q
pytest -q --cov=citedanswer --cov-report=term-missing
```

CI runs the same tests with coverage on Python 3.9, 3.10, 3.11, 3.12 and 3.13,
so please keep code compatible with 3.9 (every module starts with
`from __future__ import annotations`).

If your change touches retrieval or ranking, also run the evaluation and say
in the PR whether the numbers moved:

```bash
python -m citedanswer.evaluate examples/docs examples/questions.jsonl -k 1
```

To try the API by hand:

```bash
uvicorn citedanswer.api:app --reload
```

## Make a change

1. Open an issue first for anything bigger than a small fix, so we can agree on
   the approach before you write it.
2. Create a branch from `main`.
3. Add or update tests in `tests/` for the behaviour you change.
4. Update `README.md` if the behaviour or the public API changes, and add a line
   under a new "Unreleased" heading in `CHANGELOG.md`.
5. Open a pull request and fill in the template.

## What fits the project

Good fits: the items under "Roadmap / good first issues" in the README, more
stopword lists, better tests, clearer docs, and bug fixes with a reproducing
test.

Please discuss first before adding a heavy dependency (a vector database, a
model download, a GPU requirement). Staying light is a feature here.

## Reporting a bug

Use the bug report form under Issues. Include the citedanswer version, your
Python version, the documents and question that reproduce it (as small as
you can make them), what you expected and what you got.

Never paste an API key in an issue or a pull request.
