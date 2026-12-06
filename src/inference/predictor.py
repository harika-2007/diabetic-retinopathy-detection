"""Single-image inference with the trained deep model."""

from __future__ import annotations

import gc
import hashlib
import io
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from ..models.deep_models import GradCAM, build_model, overlay_heatmap
from ..preprocessing.classical_filters import crop_fundus, fundus_mask
from ..utils.config import Config

ImageInput = Union[np.ndarray, Image.Image, bytes, str, Path]

ADVICE = {
    0: "No signs of diabetic retinopathy detected. Routine annual screening is the usual advice.",
    1: "Signs consistent with mild non-proliferative DR. Earlier re-screening is usually advised.",
    2: "Signs consistent with moderate non-proliferative DR. Referral to an ophthalmologist is advised.",
    3: "Signs consistent with severe non-proliferative DR. Prompt referral to an ophthalmologist is advised.",
    4: "Signs consistent with proliferative DR. Urgent referral to an ophthalmologist is advised.",
}
DISCLAIMER = ("Research prototype trained on a few hundred images. It is not a medical device "
              "and must not be used to make clinical decisions.")


class InvalidImageError(ValueError):
    """The upload could not be decoded as an image."""


DEFAULT_MODEL_URL = (
    "https://media.githubusercontent.com/media/harika-2007/diabetic-retinopathy-detection/"
    "main/models/best_model.pt"
)
_LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def default_checkpoint() -> Path:
    return Path(os.environ.get("DR_MODEL_PATH", Path(Config.MODELS_DIR) / "best_model.pt"))


def _ensure_real_checkpoint(path: Path) -> None:
    """Download the real model binary if ``path`` is still a Git LFS pointer."""
    if not path.exists() or path.stat().st_size >= 4096:
        return
    raw = path.read_bytes()
    if not raw.startswith(_LFS_PREFIX):
        return
    expected_sha256 = None
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        if line.startswith("oid sha256:"):
            expected_sha256 = line.split(":", 1)[1].strip().lower()
            break
    url = os.environ.get("DR_MODEL_URL", DEFAULT_MODEL_URL)
    tmp_path = path.with_suffix(path.suffix + ".downloading")
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if expected_sha256:
            digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest().lower()
            if digest != expected_sha256:
                raise RuntimeError(f"Downloaded checkpoint SHA-256 mismatch: {digest} != {expected_sha256}")
        tmp_path.replace(path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Checkpoint {path} is a Git LFS pointer and automatic download from {url} failed: {exc}"
        ) from exc


def to_rgb_array(image: ImageInput) -> np.ndarray:
    """Decode bytes / a path / a PIL image / an array into RGB ``uint8``."""
    if isinstance(image, np.ndarray):
        arr = image
    else:
        try:
            if isinstance(image, (bytes, bytearray)):
                image = Image.open(io.BytesIO(image))
            elif isinstance(image, (str, Path)):
                image = Image.open(image)
            arr = np.asarray(image.convert("RGB"))
        except (UnidentifiedImageError, OSError) as e:
            raise InvalidImageError(f"Not a readable image: {e}") from e
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3 or min(arr.shape[:2]) < 32:
        raise InvalidImageError("Expected a colour image of at least 32x32 pixels.")
    return np.ascontiguousarray(arr[:, :, :3]).astype(np.uint8)


def input_warnings(cropped: np.ndarray) -> List[str]:
    """Cheap sanity checks that flag images unlike the training data."""
    warnings = []
    mask = fundus_mask(cropped)
    r, g, b = (float(cropped[:, :, i][mask].mean()) for i in range(3))
    if not (r > g and r > 1.15 * b):
        warnings.append("Colour balance is unlike a retinal fundus photograph (expected red to dominate). "
                        "The prediction is probably meaningless.")
    if mask.mean() < 0.35:
        warnings.append("The image is mostly dark; the retina may be poorly illuminated or cropped.")
    if float(cropped[:, :, 1][mask].std()) < 5:
        warnings.append("Very low contrast; lesions may not be visible.")
    return warnings


class Predictor:
    """Loads a checkpoint once and grades fundus photographs."""

    def __init__(self, checkpoint: str | Path | None = None, device: str | None = None):
        path = Path(checkpoint) if checkpoint else default_checkpoint()
        if not path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {path}. Train one with `python -m src.pipeline`.")
        _ensure_real_checkpoint(path)
        ckpt = torch.load(path, map_location="cpu")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # A checkpoint holds either one model or a cross-validation ensemble.
        states = ckpt.get("state_dicts") or [ckpt["state_dict"]]
        self.models = []
        for state in states:
            model = build_model(ckpt["arch"], num_classes=len(ckpt["class_names"]), pretrained=False)
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
            model.requires_grad_(False)
            self.models.append(model.to(self.device).eval())
        self.arch = ckpt["arch"]
        self.name = ckpt.get("name", path.stem)
        self.image_size = int(ckpt["image_size"])
        self.class_names = list(ckpt["class_names"])
        self.mean = torch.tensor(ckpt["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(ckpt["std"]).view(1, 3, 1, 1)
        self.checkpoint = path
        self._cams = [GradCAM(m) for m in self.models]
        del ckpt, states
        gc.collect()

    def info(self) -> Dict[str, Any]:
        return {"name": self.name, "architecture": self.arch, "ensemble_size": len(self.models),
                "image_size": self.image_size,
                "classes": self.class_names, "device": str(self.device),
                "checkpoint": self.checkpoint.name}

    def _tensor(self, cropped: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(cropped).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(self.image_size,) * 2, mode="bilinear",
                                            antialias=True, align_corners=False)
        return ((x - self.mean) / self.std).to(self.device)

    def predict(self, image: ImageInput, explain: bool = False) -> Dict[str, Any]:
        """Grade one image.

        Returns the predicted grade, per-class probabilities, the referable-DR
        probability (grade >= 2) and input-quality warnings. With
        ``explain=True`` the result also holds ``cropped`` (the preprocessed
        image) and ``heatmap`` (Grad-CAM overlay), both RGB ``uint8`` arrays.
        """
        cropped = crop_fundus(to_rgb_array(image), Config.PROCESSED_SIZE)
        x = self._tensor(cropped)
        with torch.no_grad():
            flipped = torch.flip(x, dims=[3])
            probs = torch.stack([torch.softmax((m(x) + m(flipped)) / 2, dim=1)[0] for m in self.models])
            probs = probs.mean(dim=0).cpu().numpy()
        grade = int(probs.argmax())
        p_ref = float(probs[Config.REFERABLE_MIN_GRADE:].sum())
        out: Dict[str, Any] = {
            "grade": grade,
            "label": self.class_names[grade],
            "confidence": float(probs[grade]),
            "probabilities": {n: float(p) for n, p in zip(self.class_names, probs)},
            "referable": p_ref >= 0.5,
            "referable_probability": p_ref,
            "advice": ADVICE[grade],
            "warnings": input_warnings(cropped),
            "disclaimer": DISCLAIMER,
        }
        if explain:
            cam = np.mean([c(x, grade)[0] for c in self._cams], axis=0)
            cam = cam / max(float(cam.max()), 1e-8)
            out["cropped"] = cropped
            out["heatmap"] = overlay_heatmap(cropped, cam)
        return out
