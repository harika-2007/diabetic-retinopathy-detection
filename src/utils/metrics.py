"""Evaluation metrics for 5-grade diabetic retinopathy classification."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from .config import Config

K = Config.NUM_CLASSES
REF = Config.REFERABLE_MIN_GRADE


def _qwk(y, pred) -> float:
    if len(np.unique(y)) < 2 and len(np.unique(pred)) < 2:
        return 0.0
    return float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(K))))


def _point_metrics(y: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    y_ref = (y >= REF).astype(int)
    p_ref = probs[:, REF:].sum(axis=1)
    pred_ref = (p_ref >= 0.5).astype(int)
    pos, neg = y_ref == 1, y_ref == 0
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(K)), zero_division=0)),
        "qwk": _qwk(y, pred),
        "within_one_accuracy": float(np.mean(np.abs(pred - y) <= 1)),
        "referable_auc": float(roc_auc_score(y_ref, p_ref)) if 0 < y_ref.sum() < len(y_ref) else float("nan"),
        "referable_sensitivity": float(pred_ref[pos].mean()) if pos.any() else float("nan"),
        "referable_specificity": float(1 - pred_ref[neg].mean()) if neg.any() else float("nan"),
    }


def compute_metrics(y_true, probs, n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """Full metric report from true grades and predicted class probabilities.

    * ``qwk`` - quadratic weighted kappa, the standard DR-grading metric. It
      rewards near misses (grade 2 vs 3) more than far misses (0 vs 4).
    * ``referable_*`` - binary "moderate or worse" screening task, scored from
      the summed probability of grades >= 2.
    * ``ci95`` - percentile bootstrap intervals; test sets here are small, so
      the interval matters as much as the point estimate.
    """
    y = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred = probs.argmax(axis=1)
    out: Dict[str, Any] = {"n": int(len(y))}
    out.update(_point_metrics(y, probs))

    counts = np.bincount(y, minlength=K)
    out["majority_baseline_accuracy"] = float(counts.max() / len(y))
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=list(range(K))).tolist()
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(K)), zero_division=0)
    out["per_class"] = [
        {"grade": i, "name": Config.CLASS_NAMES[i], "precision": float(prec[i]),
         "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
        for i in range(K)
    ]

    y_ref = (y >= REF).astype(int)
    if 0 < y_ref.sum() < len(y_ref):
        fpr, tpr, _ = roc_curve(y_ref, probs[:, REF:].sum(axis=1))
        out["referable_roc"] = {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}

    rng = np.random.default_rng(seed)
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "qwk", "referable_auc",
            "referable_sensitivity", "referable_specificity"]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        m = _point_metrics(y[idx], probs[idx])
        for k in keys:
            samples[k].append(m[k])
    out["ci95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                   for k, v in samples.items() if v}
    return out
