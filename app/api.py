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
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

from src.inference.predictor import DISCLAIMER, InvalidImageError, Predictor
from src.utils.config import Config

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
state: dict = {"predictor": None, "error": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state["predictor"] = Predictor()
    except Exception as e:  # keep the service up so /health can report why
        state["error"] = str(e)
    yield
    state["predictor"] = None


app = FastAPI(title="Diabetic Retinopathy Grading API", version="1.0.0",
              description=DISCLAIMER, lifespan=lifespan)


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
async def predict(file: UploadFile = File(..., description="Retinal fundus photograph (JPEG/PNG)"),
                  explain: bool = Query(False, description="Include a Grad-CAM overlay (base64 PNG)")):
    predictor = _predictor()
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image larger than 25 MB.")
    if not data:
        raise HTTPException(400, "Empty upload.")
    try:
        result = predictor.predict(data, explain=explain)
    except InvalidImageError as e:
        raise HTTPException(400, str(e)) from e
    if explain:
        result["heatmap_png_base64"] = _png_b64(result.pop("heatmap"))
        result.pop("cropped")
    result["filename"] = file.filename
    return result
