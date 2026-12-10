"""Retrieval evaluation: python -m citedanswer.evaluate docs_dir questions.jsonl [-k 3]

questions.jsonl lines: {"question": "...", "doc": "expected_file.md"}
Reports hit@k (is the expected document among the top-k retrieved chunks?) and MRR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .store import Store


def evaluate(store: Store, items: list[dict], k: int = 3) -> dict:
    hits_at_k, rr = 0, 0.0
    for it in items:
        docs = []
        for h in store.search(it["question"], k):
            if h.chunk.doc_id not in docs:
                docs.append(h.chunk.doc_id)
        if it["doc"] in docs:
            hits_at_k += 1
            rr += 1 / (docs.index(it["doc"]) + 1)
    n = len(items) or 1
    return {"n": len(items), f"hit@{k}": hits_at_k / n, "mrr": rr / n}


def load_dir(store: Store, path: Path) -> None:
    for p in sorted(path.glob("*.md")) + sorted(path.glob("*.txt")):
        store.add(p.name, p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs_dir", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    store = Store()
    load_dir(store, a.docs_dir)
    items = [json.loads(l) for l in a.questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(evaluate(store, items, a.k), indent=2))


if __name__ == "__main__":
    main()
