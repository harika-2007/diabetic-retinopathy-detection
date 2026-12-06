import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def fundus():
    """Synthetic fundus-like image: orange disc on black, a dark vessel, a bright spot."""
    import cv2

    img = np.zeros((300, 400, 3), np.uint8)
    cv2.circle(img, (200, 150), 140, (190, 100, 40), -1)
    cv2.line(img, (90, 150), (310, 170), (110, 40, 20), 3)
    cv2.circle(img, (240, 110), 5, (240, 220, 120), -1)
    noise = np.random.default_rng(0).integers(0, 12, img.shape, dtype=np.uint8)
    return np.where(img > 0, np.clip(img.astype(int) + noise, 0, 255), 0).astype(np.uint8)
