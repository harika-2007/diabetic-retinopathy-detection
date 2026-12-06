"""Manifest-based access to the prepared images."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from ..utils.config import Config


def load_manifest(dataset: Optional[str] = None, split: Optional[Sequence[str] | str] = None) -> pd.DataFrame:
    """Rows of ``data/processed/manifest.csv`` filtered by dataset and split."""
    path = Path(Config.PROCESSED_DIR) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data.download` then `python -m src.data.prepare`.")
    df = pd.read_csv(path)
    if dataset is not None:
        df = df[df["dataset"] == dataset]
    if split is not None:
        splits = [split] if isinstance(split, str) else list(split)
        df = df[df["split"].isin(splits)]
    return df.reset_index(drop=True)


def read_image(rel_path: str) -> np.ndarray:
    """Load one prepared image as an RGB ``uint8`` array."""
    full = Path(Config.PROCESSED_DIR) / rel_path
    img = cv2.imread(str(full), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {full}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_images(df: pd.DataFrame) -> Tuple[List[np.ndarray], np.ndarray]:
    """All images and grades for the rows of a manifest slice."""
    return [read_image(p) for p in df["path"]], df["grade"].to_numpy()


class FundusDataset:
    """In-memory torch-style dataset of ``(uint8 image tensor, grade)`` pairs.

    Every image is resized once to ``size`` x ``size`` and kept decoded in RAM.
    The datasets are small, so this avoids worker processes (slow to spawn on
    Windows); augmentation and normalisation happen later, on the GPU.
    """

    def __init__(self, df: pd.DataFrame, size: int):
        import torch

        self.df = df.reset_index(drop=True)
        self.labels = self.df["grade"].to_numpy()
        data = np.empty((len(self.df), size, size, 3), dtype=np.uint8)
        for i, rel in enumerate(self.df["path"]):
            img = read_image(rel)
            if img.shape[0] != size or img.shape[1] != size:
                interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
                img = cv2.resize(img, (size, size), interpolation=interp)
            data[i] = img
        self.images = torch.from_numpy(data).permute(0, 3, 1, 2).contiguous()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.images[i], int(self.labels[i])
