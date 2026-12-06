"""Handcrafted feature vector for the classical (SVM / KNN) pipeline.

The original notebook fed 1.7 million raw pixels per image to an SVM. Here the
same processing stages (contrast equalisation, wavelets, matched filtering,
Gabor filtering, K-means) are each summarised by a handful of statistics, which
gives a compact, interpretable vector of 76 numbers per image.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from ..utils.config import Config
from .classical_filters import (adaptive_histogram_equalization, apply_filters,
                                create_gabor_filter_bank, fundus_mask,
                                kmeans_segmentation, vessel_response)
from .wavelet_transforms import wavelet_denoise, wavelet_feature_extraction

_P = Config.PREPROCESSING


def _blob_stats(binary: np.ndarray, area: float, prefix: str) -> Dict[str, float]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    return {
        f"{prefix}_frac": float(binary.sum() / area),
        f"{prefix}_count": float(n - 1),
        f"{prefix}_max_blob": float(sizes.max() / area),
    }


def preprocessing_stages(img_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Run every preprocessing stage and return the intermediate images."""
    size = _P["feature_image_size"]
    if img_rgb.shape[0] != size or img_rgb.shape[1] != size:
        img_rgb = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    mask = cv2.erode(fundus_mask(img_rgb).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    green = img_rgb[:, :, 1]
    equalized = adaptive_histogram_equalization(green)
    denoised = wavelet_denoise(equalized, _P["wavelet_type"], level=2)
    vessels = vessel_response(denoised, mask)

    gabor = np.abs(apply_filters(denoised, create_gabor_filter_bank()))
    gabor[~mask] = 0

    # Morphological lesion candidates: small bright blobs (exudates) and small
    # dark blobs (microaneurysms / haemorrhages) relative to their surroundings.
    k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    bright = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, k_big)
    dark = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, k_small)
    bright[~mask] = 0
    dark[~mask] = 0

    segmented, centres, fractions = kmeans_segmentation(denoised, k=3, mask=mask)
    return {
        "original": img_rgb, "mask": mask, "green": green, "equalized": equalized,
        "denoised": denoised, "vessels": vessels, "gabor": gabor, "bright": bright,
        "dark": dark, "segmented": segmented,
        "_kmeans_centres": centres, "_kmeans_fractions": fractions,
    }


def extract_features(img_rgb: np.ndarray) -> Dict[str, float]:
    """Compute the named feature dictionary for one fundus-cropped RGB image."""
    s = preprocessing_stages(img_rgb)
    mask, eq = s["mask"], s["denoised"]
    area = float(max(1, mask.sum()))
    feats: Dict[str, float] = {}

    # 1. Colour statistics inside the field of view.
    for i, ch in enumerate("rgb"):
        vals = s["original"][:, :, i][mask]
        feats[f"{ch}_mean"] = float(vals.mean())
        feats[f"{ch}_std"] = float(vals.std())

    # 2. Histogram of the equalised green channel.
    hist = np.histogram(eq[mask], bins=12, range=(0, 256))[0] / area
    feats.update({f"hist_{i:02d}": float(v) for i, v in enumerate(hist)})

    # 3. Multi-scale wavelet energies.
    feats.update(wavelet_feature_extraction(eq, _P["wavelet_type"], _P["wavelet_levels"]))

    # 4. Vessel map from the matched filter.
    v = s["vessels"][mask]
    v_thresh = v.mean() + 1.5 * v.std()
    feats.update({"vessel_mean": float(v.mean()), "vessel_std": float(v.std()),
                  "vessel_p95": float(np.percentile(v, 95)),
                  "vessel_density": float((v > v_thresh).mean())})

    # 5. Gabor texture energy at three wavelengths.
    for lam in (6, 12, 24):
        bank = create_gabor_filter_bank(n=8, sigma=lam / 2, lambd=lam)
        g = np.abs(apply_filters(eq, bank))[mask]
        feats[f"gabor_l{lam}_mean"] = float(g.mean())
        feats[f"gabor_l{lam}_std"] = float(g.std())
        feats[f"gabor_l{lam}_p99"] = float(np.percentile(g, 99))

    # 6. Bright / dark lesion candidates.
    for name in ("bright", "dark"):
        m = s[name]
        vals = m[mask]
        feats[f"{name}_mean"] = float(vals.mean())
        feats[f"{name}_p99"] = float(np.percentile(vals, 99))
        for t in (25, 50):
            feats.update(_blob_stats((m > t) & mask, area, f"{name}_t{t}"))
    # Dark candidates that are not vessels are more specific to haemorrhages.
    non_vessel_dark = (s["dark"] > 25) & (s["vessels"] <= v_thresh) & mask
    feats.update(_blob_stats(non_vessel_dark, area, "dark_nonvessel"))

    # 7. K-means intensity clusters (dark / mid / bright).
    for i, (c, f) in enumerate(zip(s["_kmeans_centres"], s["_kmeans_fractions"])):
        feats[f"kmeans_c{i}_centre"] = float(c[0])
        feats[f"kmeans_c{i}_frac"] = float(f)
    return feats


def feature_matrix(images: List[np.ndarray], n_jobs: int = 4) -> Tuple[np.ndarray, List[str]]:
    """Feature matrix ``(n_images, n_features)`` and the feature names."""
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(extract_features)(im) for im in images)
    names = list(rows[0].keys())
    return np.array([[r[n] for n in names] for r in rows], dtype=np.float32), names
