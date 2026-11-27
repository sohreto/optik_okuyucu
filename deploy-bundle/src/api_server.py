"""Optik Okuyucu bellek içi (diske kayıt yapmayan) HTTP API sunucusu.

Mobil uygulama bu sunucuya:
- POST /api/extract-answer-key : Cevap anahtarı fotoğrafını gönderip şablon JSON alır.
- POST /api/grade-frame        : Canlı kamera karesini + seçili cevap anahtarı JSON'ını
                                 gönderip anlık puanlama ve bellek içi (base64) sonuç
                                 görseli alır. Diske hiçbir öğrenci verisi yazılmaz.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from omr_engine import extract_answer_key_from_bytes, grade_student_frame_from_bytes

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="Optik Okuyucu OMR API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_pwa_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/manifest.json")
def serve_pwa_manifest() -> FileResponse:
    return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/extract-answer-key")
async def api_extract_answer_key(file: UploadFile = File(...)) -> dict[str, Any]:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Boş görüntü gönderildi.")
    try:
        return extract_answer_key_from_bytes(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/grade-frame")
async def api_grade_frame(
    file: UploadFile = File(...),
    answer_key_json: str = Form(...),
    wrong_penalty: float = Form(0.0),
) -> dict[str, Any]:
    frame_bytes = await file.read()
    if not frame_bytes:
        raise HTTPException(status_code=400, detail="Boş kamera karesi gönderildi.")

    try:
        answer_key = json.loads(answer_key_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Geçersiz cevap anahtarı JSON.") from exc

    try:
        result, annotated_jpeg = grade_student_frame_from_bytes(
            frame_bytes,
            answer_key,
            wrong_penalty=wrong_penalty,
            include_annotated_jpeg=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if annotated_jpeg is not None:
        result["annotated_image_base64"] = base64.b64encode(annotated_jpeg).decode("ascii")
    else:
        result["annotated_image_base64"] = None

    return result


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
