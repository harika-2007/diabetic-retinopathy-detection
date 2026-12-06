"""Train and evaluate the classical pipeline (handcrafted features + SVM / KNN).

Usage::

    python -m src.training.train_classical
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

from ..data.dataset_loader import load_images, load_manifest
from ..models.classical_models import SPECS, cv_summary, fit_classical
from ..preprocessing.features import feature_matrix
from ..utils.config import Config
from ..utils.metrics import compute_metrics


def cached_features(dataset: str = "idrid"):
    """Feature matrix for every image of ``dataset`` (cached on disk)."""
    cache = Path(Config.PROCESSED_DIR) / f"features_{dataset}.npz"
    df = load_manifest(dataset)
    ids = df["image_id"].to_numpy(dtype=str)  # fixed-width unicode, never a pickled object array
    if cache.exists():
        try:
            z = np.load(cache, allow_pickle=False)
            if np.array_equal(z["image_id"], ids):
                return df, z["X"], [str(n) for n in z["names"]]
        except (ValueError, KeyError, OSError):
            pass  # stale or unreadable cache: rebuild it
    print(f"Extracting handcrafted features for {len(df)} {dataset} images ...")
    images, _ = load_images(df)
    X, names = feature_matrix(images)
    np.savez_compressed(cache, X=X, names=np.array(names, dtype=str), image_id=ids)
    return df, X, names


def main() -> None:
    df, X, names = cached_features("idrid")
    y = df["grade"].to_numpy()
    dev = df["split"].isin(["train", "val"]).to_numpy()  # CV replaces the fixed val split
    test = (df["split"] == "test").to_numpy()

    results = Path(Config.RESULTS_DIR)
    (results / "metrics").mkdir(parents=True, exist_ok=True)
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    Path(Config.MODELS_DIR).mkdir(exist_ok=True)

    F, _ = f_classif(X[dev], y[dev])
    top = sorted(zip(names, np.nan_to_num(F)), key=lambda t: -t[1])[:15]

    for kind, spec in SPECS.items():
        t0 = time.time()
        search = fit_classical(kind, X[dev], y[dev])
        probs = search.predict_proba(X[test])
        metrics = compute_metrics(y[test], probs)
        name = f"classical_{kind}"
        report = {
            "name": name, "label": spec["label"], "family": "classical",
            "description": f"{len(names)} handcrafted features (colour, wavelet, matched-filter "
                           f"vessels, Gabor texture, lesion candidates, K-means) + {spec['label']}",
            "train_data": "IDRiD train+val (413 images), 5-fold CV for tuning",
            "n_features": len(names), "cv": cv_summary(search),
            "test": {"idrid": metrics},
            "top_features": [{"feature": n, "f_score": float(f)} for n, f in top],
            "train_seconds": round(time.time() - t0, 1),
        }
        (results / "metrics" / f"{name}.json").write_text(json.dumps(report, indent=2))
        pred = pd.DataFrame(probs, columns=[f"p{i}" for i in range(Config.NUM_CLASSES)])
        pred.insert(0, "grade", y[test])
        pred.insert(0, "image_id", df.loc[test, "image_id"].to_numpy())
        pred.to_csv(results / "predictions" / f"{name}_idrid_test.csv", index=False)
        joblib.dump({"model": search.best_estimator_, "feature_names": names},
                    Path(Config.MODELS_DIR) / f"{name}.joblib")
        cv = report["cv"]
        print(f"{spec['label']:<24} CV QWK {cv['qwk_mean']:.3f}+/-{cv['qwk_std']:.3f}  "
              f"test acc {metrics['accuracy']:.3f}  QWK {metrics['qwk']:.3f}  "
              f"referable AUC {metrics['referable_auc']:.3f}  params {cv['best_params']}")


if __name__ == "__main__":
    main()
