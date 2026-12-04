"""Local HTTP API for the NIST RAG project."""

from contextlib import asynccontextmanager
import json
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = rag.load_chunks(rag.PDF_PATH)
    if not chunks:
        raise RuntimeError(f"No text could be extracted from {rag.PDF_PATH}")

    model = rag.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    app.state.chunks = chunks
    app.state.model = model
    app.state.vector_index = rag.build_index(chunks, model)
    app.state.keyword_index = rag.BM25Okapi([rag.tokenize(chunk["text"]) for chunk in chunks])
    app.state.reranker = rag.CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="NIST RAG API", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stream: bool = False


def find_evidence(question, state):
    dense = rag.retrieve(question, state.chunks, state.model, state.vector_index, top_k=20)
    keyword = rag.retrieve_bm25(question, state.chunks, state.keyword_index, top_k=20)
    ranked = rag.rerank_passages(question, [dense, keyword], state.reranker)
    return rag.select_answer_results(question, state.chunks, ranked, state.reranker)


def server_event(event, payload):
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.post("/ask", response_model=None)
def ask(body: AskRequest, request: Request):
    question = body.question.strip()
    if not question:
        return JSONResponse(status_code=422, content={"detail": "Question cannot be blank."})

    state = request.app.state
    if body.stream:
        def events():
            yield server_event("progress", {"stage": "retrieving"})
            with state.inference_lock:
                evidence = find_evidence(question, state)
                yield server_event("progress", {"stage": "generating"})
                result = rag.generate_answer(question, evidence)
            yield server_event("result", result)

        return StreamingResponse(events(), media_type="text/event-stream")

    with state.inference_lock:
        evidence = find_evidence(question, state)
        result = rag.generate_answer(question, evidence)
    status_code = 502 if result["status"] == "generation_error" else 200
    return JSONResponse(status_code=status_code, content=result)
