"""Wavelet transforms for retinal image denoising and texture features."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pywt


def discrete_wavelet_transform_2d(img: np.ndarray, wavelet: str = "haar") -> Tuple:
    """Single-level 2-D DWT. Returns ``(cA, (cH, cV, cD))``."""
    return pywt.dwt2(img, wavelet)


def inverse_discrete_wavelet_transform_2d(coeffs: Tuple, wavelet: str = "haar") -> np.ndarray:
    """Inverse of :func:`discrete_wavelet_transform_2d`."""
    return pywt.idwt2(coeffs, wavelet)


def wavelet_denoise(img: np.ndarray, wavelet: str = "haar", level: int = 2,
                    mode: str = "soft", sigma: Optional[float] = None) -> np.ndarray:
    """Denoise by thresholding detail coefficients (VisuShrink).

    The noise level is estimated from the finest diagonal sub-band with the
    median-absolute-deviation estimator unless ``sigma`` is given.
    """
    data = img.astype(np.float32)
    coeffs = pywt.wavedec2(data, wavelet, level=level)
    if sigma is None:
        finest_diag = coeffs[-1][2]
        sigma = float(np.median(np.abs(finest_diag - np.median(finest_diag))) / 0.6745)
    threshold = sigma * np.sqrt(2 * np.log(data.size))
    shrunk = [coeffs[0]] + [
        tuple(pywt.threshold(band, threshold, mode) for band in level_bands)
        for level_bands in coeffs[1:]
    ]
    out = pywt.waverec2(shrunk, wavelet)[: data.shape[0], : data.shape[1]]
    if img.dtype == np.uint8:
        return np.clip(out, 0, 255).astype(np.uint8)
    return out


def wavelet_feature_extraction(img: np.ndarray, wavelet: str = "haar",
                               level: int = 3) -> Dict[str, float]:
    """Mean energy and spread of every sub-band of a multi-level DWT.

    Fine-scale detail energy rises with small high-contrast structures such as
    microaneurysms and hard exudates; coarse scales capture larger lesions.
    """
    data = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    coeffs = pywt.wavedec2(data, wavelet, level=level)
    feats = {
        "wav_approx_mean": float(coeffs[0].mean()),
        "wav_approx_std": float(coeffs[0].std()),
    }
    # coeffs[1] is the coarsest detail level, coeffs[-1] the finest.
    for i, bands in enumerate(coeffs[1:]):
        scale = level - i
        for name, band in zip("HVD", bands):
            feats[f"wav_L{scale}{name}_energy"] = float(np.mean(band ** 2))
            feats[f"wav_L{scale}{name}_std"] = float(band.std())
    return feats
