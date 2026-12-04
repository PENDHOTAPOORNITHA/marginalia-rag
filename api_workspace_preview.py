"""Render cited pages as images for the inline workspace reader."""

from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response
import pymupdf

from api_workspace import app


@app.get("/preview", include_in_schema=False)
def preview_workspace():
    return FileResponse(Path(__file__).with_name("workspace_library.html"), media_type="text/html")


@app.get("/source/{document}/page/{page}.png", include_in_schema=False)
def source_page_image(document: str, page: int, request: Request):
    source = request.app.state.namespaces.get(document)
    if source is None or page < 1:
        raise HTTPException(404, "Source page not found.")

    with pymupdf.open(source.path) as pdf:
        if page > len(pdf):
            raise HTTPException(404, "Source page not found.")
        selected_page = pdf[page - 1]
        size = selected_page.rect
        scale = min(2, 1800 / max(size.width, size.height))
        image = selected_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return Response(image.tobytes("png"), media_type="image/png")
