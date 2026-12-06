import numpy as np

from src.preprocessing.classical_filters import (adaptive_histogram_equalization, crop_fundus,
                                                 fundus_mask, kmeans_segmentation, vessel_response)
from src.preprocessing.features import extract_features
from src.preprocessing.wavelet_transforms import wavelet_denoise, wavelet_feature_extraction


def test_crop_fundus_removes_border_and_squares(fundus):
    out = crop_fundus(fundus, 128)
    assert out.shape == (128, 128, 3) and out.dtype == np.uint8
    assert fundus_mask(out)[64].mean() > 0.95  # the disc now spans the full width


def test_crop_fundus_handles_image_without_border():
    flat = np.full((60, 90, 3), 120, np.uint8)
    assert crop_fundus(flat, 64).shape == (64, 64, 3)


def test_clahe_keeps_shape_and_raises_contrast(fundus):
    green = fundus[:, :, 1]
    eq = adaptive_histogram_equalization(fundus)
    assert eq.shape == green.shape and eq.std() >= green.std()


def test_matched_filter_responds_to_dark_line():
    img = np.full((120, 120), 160, np.uint8)
    img[:, 58:62] = 60  # dark vertical "vessel"
    resp = vessel_response(img)
    assert resp[60, 60] > 10 * (resp[60, 20] + 1e-3)


def test_kmeans_fractions_and_sorted_centres(fundus):
    seg, centres, frac = kmeans_segmentation(fundus[:, :, 1], k=3)
    assert seg.shape == fundus.shape[:2]
    assert np.isclose(frac.sum(), 1.0) and np.all(np.diff(centres[:, 0]) >= 0)


def test_wavelet_denoise_reduces_noise():
    rng = np.random.default_rng(0)
    clean = np.tile(np.linspace(50, 200, 128), (128, 1))
    noisy = np.clip(clean + rng.normal(0, 12, clean.shape), 0, 255).astype(np.uint8)
    den = wavelet_denoise(noisy)
    assert den.shape == noisy.shape and den.dtype == np.uint8
    assert np.abs(den - clean).mean() < np.abs(noisy - clean).mean()
    assert len(wavelet_feature_extraction(noisy, level=3)) == 2 + 3 * 3 * 2


def test_features_are_finite_and_deterministic(fundus):
    img = crop_fundus(fundus, 512)
    a, b = extract_features(img), extract_features(img)
    assert a == b and len(a) > 60
    assert all(np.isfinite(v) for v in a.values())
