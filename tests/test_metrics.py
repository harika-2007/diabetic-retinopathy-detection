import numpy as np

from src.utils.metrics import compute_metrics


def _onehot(y, k=5):
    p = np.zeros((len(y), k))
    p[np.arange(len(y)), y] = 1.0
    return p


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3, 4] * 6)
    m = compute_metrics(y, _onehot(y), n_boot=50)
    assert m["accuracy"] == 1 and m["qwk"] == 1 and m["referable_auc"] == 1
    assert m["referable_sensitivity"] == 1 and m["referable_specificity"] == 1
    assert np.trace(np.array(m["confusion_matrix"])) == len(y)


def test_qwk_penalises_far_misses_more():
    y = np.array([0, 0, 0, 0, 4, 4, 4, 4, 2, 2])
    near, far = y.copy(), y.copy()
    near[0], far[0] = 1, 4
    assert (compute_metrics(y, _onehot(near), n_boot=10)["qwk"]
            > compute_metrics(y, _onehot(far), n_boot=10)["qwk"])


def test_majority_baseline_and_ci():
    y = np.array([0] * 8 + [2] * 2)
    m = compute_metrics(y, _onehot(np.zeros(10, int)), n_boot=100)
    assert m["majority_baseline_accuracy"] == 0.8 == m["accuracy"]
    assert m["referable_sensitivity"] == 0
    lo, hi = m["ci95"]["accuracy"]
    assert lo <= m["accuracy"] <= hi
