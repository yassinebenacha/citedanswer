from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .llm import LLM, NO_ANSWER
from .store import Store


class DocIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


class QueryIn(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)


def create_app(store: Store | None = None, llm: LLM | None = None,
               min_rel_score: float = 0.3, answer_band: float = 0.6) -> FastAPI:
    """Build the app.

    min_rel_score keeps hits within this fraction of the query's top score.
    BM25 scores scale with corpus size, so a relative cutoff - not an absolute
    floor - is what separates "some relevance" from "no overlap": a query that
    shares no token with any chunk still scores 0 and is refused.

    answer_band is the weight floor for a hit when the extractive answer picks
    sentences: a hit below this fraction of the top score counts less, but a
    multi-part question still gets its second part answered from it. It only
    affects hits that already cleared min_rel_score.
    """
    app = FastAPI(title="citedanswer", version=__version__)
    store = store or Store()
    llm = llm or LLM.from_env()

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(store.docs), "llm": llm.enabled}

    @app.post("/documents")
    def add_document(doc: DocIn):
        return {"id": doc.id, "chunks": store.add(doc.id, doc.text)}

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str):
        if not store.remove(doc_id):
            raise HTTPException(404, "unknown document")
        return {"deleted": doc_id}

    @app.post("/query")
    def query(q: QueryIn):
        all_hits = store.search(q.question, q.k)
        top = all_hits[0].score if all_hits else 0.0
        hits = [h for h in all_hits if h.score > 0 and h.score >= min_rel_score * top]
        if not hits:
            return {"answer": NO_ANSWER, "grounded": False, "sources": []}
        try:
            answer = llm.answer(q.question, hits, min_rel=answer_band)
        except Exception as e:  # LLM down: degrade to extractive instead of failing
            raise HTTPException(502, f"LLM backend error: {type(e).__name__}") from e
        return {
            "answer": answer,
            "grounded": answer != NO_ANSWER,
            "sources": [
                {"n": i, "chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id,
                 "score": round(h.score, 3), "text": h.chunk.text}
                for i, h in enumerate(hits, 1)
            ],
        }

    return app


app = create_app()
