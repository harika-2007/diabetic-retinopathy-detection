"""Classical classifiers (SVM, KNN) on handcrafted retinal features."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..utils.config import Config

QWK_SCORER = make_scorer(cohen_kappa_score, weights="quadratic")

SPECS: Dict[str, Dict[str, Any]] = {
    "svm": {
        "label": "SVM (RBF kernel)",
        "estimator": lambda seed: SVC(kernel=Config.MODEL_PARAMS["svm_kernel"], probability=True,
                                      class_weight="balanced", random_state=seed),
        "grid": {"clf__C": [0.3, 1, 3, 10, 30], "clf__gamma": ["scale", 0.003, 0.01, 0.03]},
    },
    "knn": {
        "label": "K-Nearest Neighbours",
        "estimator": lambda seed: KNeighborsClassifier(),
        "grid": {"clf__n_neighbors": [3, 5, 9, 15, 25], "clf__weights": ["uniform", "distance"]},
    },
}


def fit_classical(kind: str, X: np.ndarray, y: np.ndarray, seed: int | None = None) -> GridSearchCV:
    """Tune and fit one classical model with stratified cross-validation.

    Features are standardised inside the pipeline, so the scaler is re-fitted
    on each training fold and no statistics leak from the held-out fold.
    Hyper-parameters are chosen by quadratic weighted kappa.
    """
    seed = Config.TRAINING["random_state"] if seed is None else seed
    spec = SPECS[kind]
    pipe = Pipeline([("scale", StandardScaler()), ("clf", spec["estimator"](seed))])
    cv = StratifiedKFold(Config.TRAINING["cv_folds"], shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, spec["grid"], scoring={"qwk": QWK_SCORER, "accuracy": "accuracy"},
                          refit="qwk", cv=cv, n_jobs=-1)
    search.fit(X, y)
    return search


def cv_summary(search: GridSearchCV) -> Dict[str, Any]:
    """Cross-validation scores of the selected hyper-parameters."""
    i = search.best_index_
    r = search.cv_results_
    return {
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "folds": search.n_splits_,
        "qwk_mean": float(r["mean_test_qwk"][i]), "qwk_std": float(r["std_test_qwk"][i]),
        "accuracy_mean": float(r["mean_test_accuracy"][i]),
        "accuracy_std": float(r["std_test_accuracy"][i]),
    }
