"""Local RAG demo with a separate search index for each source PDF."""

from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import json
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import Field
from pypdf.errors import PyPdfError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

import rag
from api import AskRequest, find_evidence, server_event
from api_feedback import save_feedback


DOCUMENTS = {
    "nist": rag.PDF_PATH,
    "doe": rag.PDF_PATH.with_name("best-practice-guide-data-center-design_0.pdf"),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for path in DOCUMENTS.values():
        if not path.is_file():
            raise RuntimeError(f"Source PDF is missing: {path}")

    model = rag.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker = rag.CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    app.state.model = model
    app.state.reranker = reranker
    app.state.namespaces = {}
    app.state.inference_lock = Lock()

    for name, path in DOCUMENTS.items():
        title = "NIST Big Data Report" if name == "nist" else "DOE Data Center Design Guide"
        app.state.namespaces[name] = index_pdf(app.state, path, title, "Sample document")

    if UPLOADS.is_dir():
        for manifest in sorted(UPLOADS.glob("*/document.json")):
            if manifest.parent.name.startswith("."):
                continue
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            path = manifest.with_name("document.pdf")
            if path.is_file():
                app.state.namespaces[manifest.parent.name] = index_pdf(
                    app.state, path, metadata["title"], "Uploaded PDF"
                )
    yield


app = FastAPI(title="Document Reader API", lifespan=lifespan)
app.add_api_route("/feedback", save_feedback, methods=["POST"])


UPLOADS = Path(__file__).resolve().parent / "workspace_uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def index_pdf(state, path, title, kind):
    chunks = rag.load_chunks(path)
    if not chunks:
        raise ValueError("No searchable text was found. Try a PDF with selectable text.")
    return SimpleNamespace(
        chunks=chunks,
        path=path,
        title=title,
        kind=kind,
        model=state.model,
        vector_index=rag.build_index(chunks, state.model),
        keyword_index=rag.BM25Okapi([rag.tokenize(chunk["text"]) for chunk in chunks]),
        reranker=state.reranker,
    )


class DocumentQuestion(AskRequest):
    document: str = Field(default="nist", min_length=1, max_length=64)


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).with_name("workspace_library.html"), media_type="text/html")


@app.get("/documents")
def documents(request: Request):
    return [
        {"id": key, "title": doc.title, "kind": doc.kind}
        for key, doc in request.app.state.namespaces.copy().items()
    ]


@app.post("/documents", status_code=201)
async def upload_pdf(request: Request):
    title = request.query_params.get("name", "Uploaded PDF").strip()[:160] or "Uploaded PDF"
    UPLOADS.mkdir(exist_ok=True)
    key = uuid4().hex
    state = request.app.state

    with TemporaryDirectory(dir=UPLOADS, prefix=".incoming-") as temporary:
        directory = Path(temporary)
        path = directory / "document.pdf"
        size = 0
        with path.open("wb") as file:
            async for block in request.stream():
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Choose a PDF no larger than 20 MB.")
                file.write(block)
        with path.open("rb") as file:
            if not file.read(1024).lstrip().startswith(b"%PDF-"):
                raise HTTPException(415, "Choose a valid PDF file.")

        def save_document():
            with state.inference_lock:
                doc = index_pdf(state, path, title, "Uploaded PDF")
                directory.joinpath("document.json").write_text(
                    json.dumps({"title": title}), encoding="utf-8"
                )
                destination = UPLOADS / key
                directory.rename(destination)
                doc.path = destination / path.name
                state.namespaces[key] = doc

        try:
            await run_in_threadpool(save_document)
        except (ValueError, PyPdfError) as error:
            raise HTTPException(422, "This PDF could not be read or has no searchable text.") from error

    return {"id": key, "title": title, "kind": "Uploaded PDF"}


@app.get("/source/{document}.pdf", include_in_schema=False)
def source_pdf(document: str, request: Request):
    doc = request.app.state.namespaces.get(document)
    if doc is None:
        raise HTTPException(404, "Document not found.")
    return FileResponse(doc.path, media_type="application/pdf")


@app.post("/ask", response_model=None)
def ask(body: DocumentQuestion, request: Request):
    question = body.question.strip()
    if not question:
        return JSONResponse(status_code=422, content={"detail": "Question cannot be blank."})

    state = request.app.state
    namespace = state.namespaces.get(body.document)
    if namespace is None:
        raise HTTPException(404, "Document not found.")

    def run_answer(evidence):
        result = rag.generate_answer(question, evidence)
        for citation in result["citations"]:
            if namespace.kind == "Uploaded PDF":
                citation["document"] = namespace.title
            citation["source_url"] = (
                f"/source/{body.document}.pdf#page={citation['pdf_page']}"
            )
        return result

    if body.stream:
        def events():
            yield server_event("progress", {"stage": "retrieving"})
            with state.inference_lock:
                evidence = find_evidence(question, namespace)
                yield server_event("progress", {"stage": "generating"})
                result = run_answer(evidence)
            yield server_event("result", result)

        return StreamingResponse(events(), media_type="text/event-stream")

    with state.inference_lock:
        result = run_answer(find_evidence(question, namespace))
    code = 502 if result["status"] == "generation_error" else 200
    return JSONResponse(status_code=code, content=result)
