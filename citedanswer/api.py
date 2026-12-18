from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .llm import LLM
from .pipeline import LLMBackendError, run_query
from .store import Store


class DocIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


class QueryIn(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)


class DocOut(BaseModel):
    id: str
    chunks: int


class DeletedOut(BaseModel):
    deleted: str


class HealthOut(BaseModel):
    status: str
    documents: int
    llm: bool


class SourceOut(BaseModel):
    n: int = Field(description="Number used for this passage in the answer's citations, from 1")
    chunk_id: str
    doc_id: str
    score: float = Field(description="BM25 score, rounded to 3 decimals")
    text: str = Field(description="The passage, verbatim from the document")
    cited: bool = Field(description="True when the returned answer cites this passage")


class QueryOut(BaseModel):
    answer: str = Field(description="The answer, or the refusal sentence")
    grounded: bool = Field(description="True only when the answer passed the citation check")
    sources: List[SourceOut] = Field(description="Passages retrieved for the question, cited or not")


def create_app(store: Store | None = None, llm: LLM | None = None,
               min_rel_score: float = 0.3, answer_band: float = 0.6,
               min_coverage: float = 0.0, max_question_chars: int = 2_000,
               max_document_chars: int = 1_000_000) -> FastAPI:
    """Build the app.

    min_rel_score keeps hits within this fraction of the query's top score.
    BM25 scores scale with corpus size, so a relative cutoff - not an absolute
    floor - is what separates "some relevance" from "no overlap": a query that
    shares no token with any chunk still scores 0 and is refused.

    answer_band is the weight floor for a hit when the extractive answer picks
    sentences: a hit below this fraction of the top score counts less, but a
    multi-part question still gets its second part answered from it. It only
    affects hits that already cleared min_rel_score.

    min_coverage (0 = off) refuses a question when less than this share of its
    terms appears in the retrieved passages. It refuses more unanswerable
    questions and some answerable ones; see the README for measured numbers.

    max_question_chars and max_document_chars bound the request fields (422 when
    exceeded). They do not bound the HTTP body: set a body size limit in the
    proxy in front of the app.
    """
    app = FastAPI(title="citedanswer", version=__version__)
    store = store or Store()
    llm = llm or LLM.from_env()

    @app.get("/health", response_model=HealthOut)
    def health():
        return {"status": "ok", "documents": len(store.docs), "llm": llm.enabled}

    @app.post("/documents", response_model=DocOut)
    def add_document(doc: DocIn):
        if len(doc.text) > max_document_chars:
            raise HTTPException(422, f"text is longer than {max_document_chars} characters")
        return {"id": doc.id, "chunks": store.add(doc.id, doc.text)}

    @app.delete("/documents/{doc_id:path}", response_model=DeletedOut)
    def delete_document(doc_id: str):
        if not store.remove(doc_id):
            raise HTTPException(404, "unknown document")
        return {"deleted": doc_id}

    @app.post("/query", response_model=QueryOut)
    def query(q: QueryIn):
        if len(q.question) > max_question_chars:
            raise HTTPException(422, f"question is longer than {max_question_chars} characters")
        try:
            result = run_query(store, llm, q.question, q.k, min_rel_score=min_rel_score,
                               answer_band=answer_band, min_coverage=min_coverage)
        except LLMBackendError as e:  # unreachable or malformed reply: fail loudly, never guess
            raise HTTPException(502, f"LLM backend error: {e.kind}") from e
        return result.to_dict()

    return app


app = create_app()
