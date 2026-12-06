"""Central configuration: paths, class names and default hyper-parameters."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

ROOT = Path(os.environ.get("DR_PROJECT_ROOT", Path(__file__).resolve().parents[2]))


class Config:
    """Project settings. Paths can be overridden with environment variables."""

    ROOT_DIR = str(ROOT)
    DATA_DIR = os.environ.get("DR_DATA_DIR", str(ROOT / "data"))
    RAW_DIR = str(Path(DATA_DIR) / "raw")
    PROCESSED_DIR = str(Path(DATA_DIR) / "processed")
    MODELS_DIR = os.environ.get("DR_MODELS_DIR", str(ROOT / "models"))
    RESULTS_DIR = os.environ.get("DR_RESULTS_DIR", str(ROOT / "results"))

    CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    NUM_CLASSES = 5
    # Grade >= 2 (moderate or worse) is the usual "refer to an ophthalmologist" cut-off.
    REFERABLE_MIN_GRADE = 2

    # Size (pixels, square) of the cached, fundus-cropped images.
    PROCESSED_SIZE = 512

    PREPROCESSING = {
        "clahe_clip": 2.0,
        "clahe_grid": 8,
        "wavelet_type": "haar",
        "wavelet_levels": 3,
        "gabor_filters": 16,
        "gabor_ksize": 31,
        "gabor_sigma": 6,
        "gabor_lambda": 12,
        "gabor_gamma": 0.37,
        "kmeans_clusters": 2,
        "gaussian_sigma": 2.0,
        "gaussian_length": 9,
        "matched_filter_orientations": 12,
        "feature_image_size": 512,
    }

    MODEL_PARAMS = {
        "svm_kernel": "rbf",
        "svm_c": 1.0,
        "knn_neighbors": 3,
        "cnn_hidden_dim": 512,
        "cnn_num_classes": 5,
        "image_size": 448,
        "batch_size": 16,
        "epochs": 30,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
    }

    TRAINING = {
        "val_size": 0.2,
        "random_state": 42,
        "cv_folds": 5,
    }

    _SECTIONS = ("PREPROCESSING", "MODEL_PARAMS", "TRAINING")

    @classmethod
    def update_config(cls, config_dict: Dict[str, Any]) -> None:
        """Merge ``{"SECTION": {key: value}}`` into the matching section."""
        for section, values in config_dict.items():
            name = section.upper()
            if name not in cls._SECTIONS:
                raise KeyError(f"Unknown config section: {section}")
            getattr(cls, name).update(values)

    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        return {name: dict(getattr(cls, name)) for name in cls._SECTIONS}

    @classmethod
    def save_config(cls, filepath: str) -> None:
        with open(filepath, "w") as f:
            json.dump(cls.to_dict(), f, indent=2)

    @classmethod
    def load_config(cls, filepath: str) -> None:
        with open(filepath) as f:
            cls.update_config(json.load(f))
