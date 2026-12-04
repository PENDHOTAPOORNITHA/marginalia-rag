"""Document management for the local Marginalia workspace."""

import logging
from pathlib import Path
import re

from fastapi import HTTPException, Request, Response
from fastapi.responses import FileResponse

from api_workspace import UPLOADS
from api_workspace_preview import app


logger = logging.getLogger(__name__)


@app.get("/library", include_in_schema=False)
def library_workspace():
    return FileResponse(Path(__file__).with_name("workspace_library.html"), media_type="text/html")


@app.delete("/documents/{document}", status_code=204)
def remove_document(document: str, request: Request):
    state = request.app.state
    with state.inference_lock:
        source = state.namespaces.get(document)
        if source is None:
            raise HTTPException(404, "Document not found.")
        if source.kind != "Uploaded PDF" or not re.fullmatch(r"[0-9a-f]{32}", document):
            raise HTTPException(403, "Sample documents cannot be removed.")

        directory = UPLOADS / document
        pdf = directory / "document.pdf"
        if source.path != pdf:
            raise HTTPException(409, "The uploaded PDF could not be located.")

        try:
            pdf.unlink(missing_ok=True)
        except OSError as error:
            logger.exception("Could not remove uploaded PDF %s", document)
            raise HTTPException(409, "Could not remove the PDF. Close any open PDF tabs and try again.") from error

        del state.namespaces[document]
        try:
            (directory / "document.json").unlink(missing_ok=True)
            directory.rmdir()
        except OSError:
            logger.warning("Could not clean up upload metadata for %s", document, exc_info=True)

    return Response(status_code=204)
