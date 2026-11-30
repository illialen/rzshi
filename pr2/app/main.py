"""Сторінка та маршрути FastAPI."""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from starlette.concurrency import run_in_threadpool

from . import detector

app = FastAPI(title="Детекція обʼєктів — ПР2")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку із завантаженням зображення."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/detect")
async def api_detect(
    image: UploadFile = File(...),
    confidence: float = Query(detector.DEFAULT_CONFIDENCE, ge=0.01, le=1),
):
    max_bytes = 10 * 1024 * 1024
    try:
        content = await image.read(max_bytes + 1)
    finally:
        await image.close()
    if len(content) > max_bytes:
        raise HTTPException(413, "Максимальний розмір файлу — 10 МіБ.")
    try:
        return await run_in_threadpool(detector.detect, content, confidence)
    except detector.DetectionError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
