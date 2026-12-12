"""Optional FastAPI service exposing the same engine for programmatic callers.

    uv run uvicorn src.api:app --reload
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.extractor import DocumentLoadError, ExtractionResult, SchemaExtractor, default_backend, load_document
from src.fallback import DeadLetterQueue

load_dotenv()
app = FastAPI(title="Structured Data Extractor", version="0.1.0")
DLQ = DeadLetterQueue(os.getenv("DLQ_PATH", "dlq/dead_letters.jsonl"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractionResult)
async def extract(file: UploadFile | None = File(default=None), text: str | None = Form(default=None),
                  reflection: bool = Form(default=True), max_retries: int = Form(default=3, ge=0, le=5)):
    if file is None and not text:
        raise HTTPException(422, "Provide a file upload or a 'text' form field")
    try:
        if file is not None:
            document, name = load_document(await file.read(), file.filename or "upload"), file.filename
        else:
            document, name = load_document(text, "pasted.html"), "pasted"
    except DocumentLoadError as exc:
        raise HTTPException(422, str(exc)) from exc
    extractor = SchemaExtractor(default_backend(), max_retries=max_retries,
                                reflection_enabled=reflection, dlq=DLQ)
    return await extractor.aextract(document, name or "document")


@app.get("/dlq")
def dlq_entries() -> list[dict]:
    return DLQ.read_all()
