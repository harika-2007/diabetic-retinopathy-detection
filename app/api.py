"""REST API for diabetic retinopathy grading.

Run locally::

    uvicorn app.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
GET  /health    liveness + whether a model is loaded
GET  /model     model metadata and its held-out test metrics
POST /predict   multipart upload (field ``file``); ``?explain=true`` adds a Grad-CAM PNG
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.inference.predictor import DISCLAIMER, InvalidImageError, Predictor
from src.utils.config import Config

logger = logging.getLogger("dr_api")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
state: dict = {"predictor": None, "error": None}


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        threads = max(1, int(os.environ.get("TORCH_NUM_THREADS", "1")))
        torch.set_num_threads(threads)
    except (ValueError, RuntimeError):
        pass
    try:
        state["predictor"] = Predictor()
        state["error"] = None
        logger.info("Predictor loaded: %s", state["predictor"].info())
    except Exception as e:  # keep the service up so /health can report why
        state["error"] = str(e)
        logger.exception("Failed to load predictor")
    yield
    state["predictor"] = None


app = FastAPI(title="Diabetic Retinopathy Grading API", version="1.0.0",
              description=DISCLAIMER, lifespan=lifespan)

_origins = _cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_origins != ["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _predictor() -> Predictor:
    if state["predictor"] is None:
        raise HTTPException(503, f"Model not loaded: {state['error']}")
    return state["predictor"]


def _png_b64(arr) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def root():
    return {"service": app.title, "version": app.version, "docs": "/docs", "disclaimer": DISCLAIMER}


@app.get("/health")
def health():
    ok = state["predictor"] is not None
    return {"status": "ok" if ok else "degraded", "model_loaded": ok, "error": state["error"]}


@app.get("/model")
def model():
    info = _predictor().info()
    summary = Path(Config.RESULTS_DIR) / "summary.json"
    if summary.exists():
        best = json.loads(summary.read_text()).get("best_model", {})
        info["test_metrics"] = best.get("headline")
        info["evaluated_on"] = best.get("evaluated_on")
    return info


@app.post("/predict")
async def predict(request: Request,
                  file: UploadFile = File(..., description="Retinal fundus photograph (JPEG/PNG)"),
                  explain: bool = Query(False, description="Include a Grad-CAM overlay (base64 PNG)")):
    predictor = _predictor()
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES + 1024 * 1024:
                raise HTTPException(413, "Image larger than 25 MB.")
        except ValueError:
            pass
    if file.content_type and not (
        file.content_type.startswith("image/") or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(400, f"Unsupported content type '{file.content_type}'. Upload an image file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image larger than 25 MB.")
    if not data:
        raise HTTPException(400, "Empty upload.")
    try:
        result = predictor.predict(data, explain=explain)
    except InvalidImageError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        logger.exception("Unexpected inference failure")
        raise HTTPException(500, "Inference failed on the uploaded image.") from e
    if explain:
        result["heatmap_png_base64"] = _png_b64(result.pop("heatmap"))
        result["cropped_png_base64"] = _png_b64(result.pop("cropped"))
    result["filename"] = file.filename
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
