import io

import numpy as np
import pytest
from PIL import Image

from src.inference.predictor import default_checkpoint

pytestmark = pytest.mark.skipif(not default_checkpoint().exists(), reason="no trained model")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.api import app

    with TestClient(app) as c:
        yield c


def _jpeg(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def test_health_and_model(client):
    assert client.get("/health").json()["model_loaded"] is True
    assert len(client.get("/model").json()["classes"]) == 5


def test_predict(client, fundus):
    r = client.post("/predict", files={"file": ("eye.jpg", _jpeg(fundus), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["grade"] <= 4
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert "heatmap_png_base64" not in body


def test_predict_with_explanation(client, fundus):
    r = client.post("/predict?explain=true", files={"file": ("eye.jpg", _jpeg(fundus), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert len(body["heatmap_png_base64"]) > 1000
    assert len(body["cropped_png_base64"]) > 1000


def test_cors_and_non_image_content_type(client):
    r = client.get("/health", headers={"Origin": "https://example.streamlit.app"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"
    bad = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert bad.status_code == 400


def test_non_fundus_image_is_flagged(client):
    blue = np.zeros((200, 200, 3), np.uint8)
    blue[:, :, 2] = 200
    body = client.post("/predict", files={"file": ("x.jpg", _jpeg(blue), "image/jpeg")}).json()
    assert body["warnings"]


def test_rejects_garbage(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400
    assert client.post("/predict").status_code == 422
