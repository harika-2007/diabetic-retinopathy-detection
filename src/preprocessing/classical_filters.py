"""Classical image-processing building blocks for retinal fundus images.

Everything here works on ``uint8`` numpy arrays. Colour images are RGB.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from ..utils.config import Config

_P = Config.PREPROCESSING


# --------------------------------------------------------------------------- #
# Field-of-view handling
# --------------------------------------------------------------------------- #
def fundus_mask(img: np.ndarray, rel_thresh: float = 0.06) -> np.ndarray:
    """Boolean mask of the illuminated retina (the camera field of view)."""
    gray = img if img.ndim == 2 else img.max(axis=2)
    thresh = max(8.0, rel_thresh * float(gray.max()))
    mask = (gray > thresh).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.ones(gray.shape, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def crop_fundus(img: np.ndarray, size: int | None = None) -> np.ndarray:
    """Crop to the retina's bounding box, pad to a square and resize.

    Removes the black camera border so every image shows the retina at the
    same scale regardless of the camera's sensor size or aspect ratio.
    """
    size = size or Config.PROCESSED_SIZE
    h, w = img.shape[:2]
    step = max(1, min(h, w) // 512)
    mask = fundus_mask(img[::step, ::step])
    ys, xs = np.where(mask)
    if len(ys) < 0.05 * mask.size:  # nothing that looks like a field of view
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0, y1 = ys.min() * step, min(h, (ys.max() + 1) * step)
        x0, x1 = xs.min() * step, min(w, (xs.max() + 1) * step)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    top, left = (side - ch) // 2, (side - cw) // 2
    crop = cv2.copyMakeBorder(crop, top, side - ch - top, left, side - cw - left,
                              cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


# --------------------------------------------------------------------------- #
# Contrast enhancement
# --------------------------------------------------------------------------- #
def to_gray(img: np.ndarray) -> np.ndarray:
    """Green channel of an RGB image (best vessel/lesion contrast), or the input if already 2-D."""
    return img if img.ndim == 2 else img[:, :, 1]


def adaptive_histogram_equalization(img: np.ndarray, clip_limit: float | None = None,
                                    grid: int | None = None) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit or _P["clahe_clip"],
                            tileGridSize=(grid or _P["clahe_grid"],) * 2)
    return clahe.apply(to_gray(img))


# --------------------------------------------------------------------------- #
# Matched filtering (vessel enhancement)
# --------------------------------------------------------------------------- #
def gaussian_matched_filter_kernel(L: int, sigma: float, t: int = 3) -> np.ndarray:
    """Zero-mean Gaussian line-profile kernel (Chaudhuri et al., 1989).

    The profile runs along x; it is constant along y for ``L`` pixels, so the
    un-rotated kernel responds to vertical line segments.
    """
    half = int(t * sigma)
    x = np.arange(-half, half + 1, dtype=np.float32)
    profile = np.exp(-(x ** 2) / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)
    kernel = np.tile(profile, (int(L), 1))
    return kernel - kernel.mean()


def create_matched_filter_bank(K: np.ndarray, n: int = 12) -> List[np.ndarray]:
    """Rotate ``K`` through 180 degrees in ``n`` steps."""
    side = int(np.ceil(np.hypot(*K.shape))) | 1  # odd, large enough for any rotation
    pad_y, pad_x = (side - K.shape[0]) // 2, (side - K.shape[1]) // 2
    base = np.zeros((side, side), np.float32)
    base[pad_y:pad_y + K.shape[0], pad_x:pad_x + K.shape[1]] = K
    centre = ((side - 1) / 2, (side - 1) / 2)
    bank = []
    for i in range(n):
        rot = cv2.getRotationMatrix2D(centre, i * 180.0 / n, 1.0)
        k = cv2.warpAffine(base, rot, (side, side), flags=cv2.INTER_LINEAR)
        bank.append(k - k.mean())
    return bank


def apply_filters(im: np.ndarray, kernels: List[np.ndarray]) -> np.ndarray:
    """Maximum response over a filter bank, as ``float32`` (no clipping)."""
    src = im.astype(np.float32)
    out = cv2.filter2D(src, cv2.CV_32F, kernels[0])
    for k in kernels[1:]:
        np.maximum(out, cv2.filter2D(src, cv2.CV_32F, k), out=out)
    return out


def vessel_response(gray_eq: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Matched-filter vessel map. Vessels are dark, so the image is inverted first."""
    kernel = gaussian_matched_filter_kernel(_P["gaussian_length"], _P["gaussian_sigma"])
    bank = create_matched_filter_bank(kernel, _P["matched_filter_orientations"])
    resp = np.maximum(apply_filters(255 - gray_eq, bank), 0)
    if mask is not None:
        resp[~mask] = 0
    return resp


# --------------------------------------------------------------------------- #
# Gabor texture filters
# --------------------------------------------------------------------------- #
def create_gabor_filter_bank(n: int | None = None, ksize: int | None = None,
                             sigma: float | None = None, lambd: float | None = None,
                             gamma: float | None = None) -> List[np.ndarray]:
    """Bank of ``n`` zero-mean Gabor kernels evenly spaced over 180 degrees."""
    n = n or _P["gabor_filters"]
    ksize = ksize or _P["gabor_ksize"]
    sigma = sigma or _P["gabor_sigma"]
    lambd = lambd or _P["gabor_lambda"]
    gamma = gamma or _P["gabor_gamma"]
    bank = []
    for theta in np.arange(0, np.pi, np.pi / n):
        k = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0, ktype=cv2.CV_32F)
        k -= k.mean()
        bank.append(k / np.abs(k).sum())
    return bank


# --------------------------------------------------------------------------- #
# K-means segmentation
# --------------------------------------------------------------------------- #
def kmeans_segmentation(img: np.ndarray, k: int | None = None,
                        mask: np.ndarray | None = None,
                        seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster pixel values with K-means++.

    Returns ``(segmented, centres, fractions)`` where ``segmented`` has every
    pixel replaced by its cluster centre, ``centres`` are sorted dark to
    bright and ``fractions`` is the share of (masked) pixels in each cluster.
    """
    k = k or _P["kmeans_clusters"]
    channels = 1 if img.ndim == 2 else img.shape[2]
    pixels = img.reshape(-1, channels).astype(np.float32)
    sel = np.ones(len(pixels), bool) if mask is None else mask.reshape(-1)
    sample = pixels[sel]
    if len(sample) > 40000:  # a subsample is plenty to place k centres
        sample = sample[np.random.default_rng(seed).choice(len(sample), 40000, replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centres = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centres = centres[np.argsort(centres.sum(axis=1))]
    dist = ((pixels[:, None, :] - centres[None]) ** 2).sum(axis=2)
    labels = dist.argmin(axis=1)
    fractions = np.bincount(labels[sel], minlength=k) / max(1, int(sel.sum()))
    segmented = centres[labels].astype(np.uint8).reshape(img.shape)
    if mask is not None:
        segmented[~mask] = 0
    return segmented, centres, fractions
