"""Serve the demo and save local answer feedback."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import UUID

from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api import app
from rag import PDF_PATH


FEEDBACK_PATH = Path(__file__).with_name("feedback.sqlite3")


class Citation(BaseModel):
    document: str = Field(min_length=1, max_length=255)
    pdf_page: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=8000)


class Feedback(BaseModel):
    response_id: UUID
    rating: Literal["up", "down"]
    question: str = Field(min_length=1, max_length=2000)
    answer_status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1, max_length=16000)
    citations: list[Citation] = Field(max_length=100)


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).with_name("feedback.html"), media_type="text/html")


@app.get("/source.pdf", include_in_schema=False)
def source_pdf():
    return FileResponse(PDF_PATH, media_type="application/pdf")


@app.post("/feedback")
def save_feedback(body: Feedback):
    citations = json.dumps([item.model_dump() for item in body.citations], ensure_ascii=False)
    with closing(sqlite3.connect(FEEDBACK_PATH)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                response_id TEXT PRIMARY KEY,
                rating TEXT NOT NULL,
                question TEXT NOT NULL,
                answer_status TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            INSERT INTO feedback (
                response_id, rating, question, answer_status, answer, citations_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(response_id) DO UPDATE SET
                rating = excluded.rating, updated_at = CURRENT_TIMESTAMP
        """, (str(body.response_id), body.rating, body.question,
              body.answer_status, body.answer, citations))
    return {"saved": True, "rating": body.rating}
