"""Collect every run into ``results/summary.json`` and render the figures.

* picks the deployed model (best IDRiD *validation* QWK - the test set is
  never used for selection) and copies it to ``models/best_model.pt``
* writes sample images, preprocessing stages and Grad-CAM examples for the dashboard
* renders the README figures in ``assets/screenshots``

Usage::

    python -m src.training.report
"""

from __future__ import annotations

import json
import platform
import shutil
from datetime import date
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.dataset_loader import load_manifest, read_image
from ..preprocessing.features import preprocessing_stages
from ..utils.config import Config

RESULTS = Path(Config.RESULTS_DIR)
FIGS = RESULTS / "figures"
SHOTS = Path(Config.ROOT_DIR) / "assets" / "screenshots"
NAMES = Config.CLASS_NAMES
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
HEADLINE = ("accuracy", "balanced_accuracy", "macro_f1", "qwk", "within_one_accuracy",
            "referable_auc", "referable_sensitivity", "referable_specificity")

STAGES = [
    ("original", "1. Cropped fundus", "Black camera border removed; retina scaled to 512 px."),
    ("green", "2. Green channel", "Vessels and red lesions have the highest contrast in green."),
    ("equalized", "3. CLAHE", "Local contrast equalisation evens out uneven illumination."),
    ("denoised", "4. Wavelet denoising", "Haar wavelet shrinkage removes sensor noise, keeps edges."),
    ("vessels", "5. Matched filter", "Gaussian line detectors at 12 orientations trace the vessels."),
    ("gabor", "6. Gabor texture", "Oriented band-pass filters respond to fine texture."),
    ("bright", "7. Bright candidates", "Top-hat transform isolates small bright blobs (exudates)."),
    ("dark", "8. Dark candidates", "Black-hat transform isolates small dark blobs (haemorrhages, microaneurysms)."),
    ("segmented", "9. K-means (k=3)", "Pixels clustered into dark / mid / bright intensity groups."),
]


def _save_rgb(path: Path, img: np.ndarray, size: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        hi = np.percentile(img, 99.7) or 1.0
        img = np.clip(img / hi * 255, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def load_runs() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted((RESULTS / "metrics").glob("*.json"))}


def select_best(runs: dict) -> str:
    """Deployed model: best validation QWK, never the test score.

    Cross-validated ensembles are preferred when present: their validation
    score covers all 413 training images with no checkpoint picking, whereas a
    single model's score comes from the 83 images that also chose its checkpoint.
    """
    deep = {n: r for n, r in runs.items() if r["family"] == "deep" and "idrid" in r.get("val", {})}
    cv = {n: r for n, r in deep.items() if "cv" in r}
    pool = cv or deep
    return max(pool, key=lambda n: (pool[n]["val"]["idrid"]["qwk"], pool[n]["val"]["idrid"]["accuracy"]))


# --------------------------------------------------------------------------- #
# Images for the dashboard
# --------------------------------------------------------------------------- #
def export_samples() -> None:
    df = load_manifest("idrid", "train")
    for g in range(Config.NUM_CLASSES):
        rows = df[df["grade"] == g].head(3)
        for j, rel in enumerate(rows["path"]):
            _save_rgb(FIGS / "samples" / f"grade{g}_{j}.jpg", read_image(rel), 320)


def export_stages() -> None:
    df = load_manifest("idrid", "train")
    rel = df[df["grade"] == 3]["path"].iloc[0]
    stages = preprocessing_stages(read_image(rel))
    for key, _, _ in STAGES:
        _save_rgb(FIGS / "stages" / f"{key}.jpg", stages[key], 384)


def export_gradcam(best_name: str) -> list:
    from ..inference.predictor import Predictor

    out_dir = RESULTS / "gradcam"
    shutil.rmtree(out_dir, ignore_errors=True)
    predictor = Predictor(Path(Config.MODELS_DIR) / "best_model.pt")
    df = load_manifest("idrid", "test")
    preds = pd.read_csv(RESULTS / "predictions" / f"{best_name}_idrid_test.csv")
    probs = preds[[f"p{i}" for i in range(Config.NUM_CLASSES)]].to_numpy()
    df = df.assign(pred=probs.argmax(1), conf=probs.max(1))
    chosen = []
    for g in range(Config.NUM_CLASSES):
        sub = df[df["grade"] == g]
        right = sub[sub["pred"] == g].sort_values("conf", ascending=False).head(2)
        wrong = sub[sub["pred"] != g].sort_values("conf", ascending=False).head(1)
        chosen += [right, wrong]
    index = []
    for _, row in pd.concat(chosen).iterrows():
        res = predictor.predict(read_image(row["path"]), explain=True)
        stem = row["image_id"].replace("/", "_")
        _save_rgb(out_dir / f"{stem}_image.jpg", res["cropped"], 384)
        _save_rgb(out_dir / f"{stem}_cam.jpg", res["heatmap"], 384)
        index.append({"image_id": row["image_id"], "file": stem, "true": int(row["grade"]),
                      "pred": int(res["grade"]), "confidence": round(res["confidence"], 3),
                      "correct": bool(res["grade"] == row["grade"])})
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))
    return index


# --------------------------------------------------------------------------- #
# Static figures for the README
# --------------------------------------------------------------------------- #
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_comparison(runs: dict, order: list) -> None:
    labels = [runs[n]["label"] for n in order]
    m = [runs[n]["test"]["idrid"] for n in order]
    qwk = [x["qwk"] for x in m]
    lo = [x["qwk"] - x["ci95"]["qwk"][0] for x in m]
    hi = [x["ci95"]["qwk"][1] - x["qwk"] for x in m]
    colors = [ORANGE if runs[n]["family"] == "classical" else BLUE for n in order]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(order) + 1.6))
    y = np.arange(len(order))[::-1]
    ax.barh(y, qwk, color=colors, height=0.55, xerr=[lo, hi],
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
    ax.set_yticks(y, labels, color=INK)
    for yi, x in zip(y, m):
        ax.text(max(x["ci95"]["qwk"][1], 0) + 0.02, yi, f"{x['qwk']:.2f}", va="center", color=INK)
    ax.set_xlim(min(0, min(x["ci95"]["qwk"][0] for x in m)) - 0.02, 1.0)
    ax.set_xlabel("Quadratic weighted kappa on the IDRiD test set (103 images) - bars: 95% bootstrap CI",
                  color=MUTED)
    ax.set_title("Grading agreement by model (orange: classical, blue: deep)", loc="left", color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(SHOTS / "model_comparison.png", dpi=150)
    plt.close(fig)


def fig_confusion(run: dict) -> None:
    cm = np.array(run["test"]["idrid"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#0d366b"]))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else INK)
    ax.set_xticks(range(5), NAMES, rotation=30, ha="right")
    ax.set_yticks(range(5), NAMES)
    ax.set_xlabel("Predicted grade", color=MUTED)
    ax.set_ylabel("True grade", color=MUTED)
    ax.set_title(f"{run['label']}\nIDRiD test set confusion matrix", loc="left", color=INK, fontsize=11)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(SHOTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def fig_curves(run: dict) -> None:
    h = run["history"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (a, b, title) in zip(axes, [("train_loss", "val_loss", "Loss"),
                                        ("train_accuracy", "val_accuracy", "Accuracy")]):
        ax.plot(ep, h[a], color=BLUE, linewidth=2, label="Training")
        ax.plot(ep, h[b], color=ORANGE, linewidth=2, label="Validation")
        ax.axvline(run["params"]["best_epoch"], color=MUTED, linewidth=1, linestyle=":")
        ax.set_title(f"{title} per epoch", loc="left", color=INK)
        ax.set_xlabel("Epoch (dotted line: checkpoint kept)", color=MUTED)
        ax.legend(frameon=False)
        _style(ax)
    fig.suptitle(run["label"], x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(SHOTS / "training_curves.png", dpi=150)
    plt.close(fig)


def _strip(paths, titles, out, cols, suptitle):
    rows = int(np.ceil(len(paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, p, t in zip(np.ravel(axes), paths, titles):
        ax.imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=9, color=INK)
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(SHOTS / out, dpi=130)
    plt.close(fig)


def build_report() -> dict:
    runs = load_runs()
    if not runs:
        raise FileNotFoundError("No results found. Run `python -m src.pipeline` first.")
    best_name = select_best(runs)
    best = runs[best_name]
    shutil.copyfile(Path(Config.MODELS_DIR) / f"{best_name}.pt", Path(Config.MODELS_DIR) / "best_model.pt")

    order = sorted(runs, key=lambda n: -runs[n]["test"]["idrid"]["qwk"])
    manifest = load_manifest()
    counts = (manifest.groupby(["dataset", "split", "grade"]).size().unstack(fill_value=0))
    # Not every dataset has all three splits (full-res APTOS is train/val only).
    datasets = {ds: {split: [int(v) for v in counts.loc[(ds, split)]] for split in ("train", "val", "test")
                     if (ds, split) in counts.index}
                for ds in manifest["dataset"].unique()}

    FIGS.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    export_samples()
    export_stages()
    cam_index = export_gradcam(best_name)

    for old in ("confusion_matrix_example.png", "training_curves_example.png", "preprocessing_demo.png"):
        (SHOTS / old).unlink(missing_ok=True)
    fig_comparison(runs, order)
    fig_confusion(best)
    fig_curves(best)
    _strip([FIGS / "samples" / f"grade{g}_0.jpg" for g in range(5)],
           [f"Grade {g}: {NAMES[g]}" for g in range(5)], "dataset_samples.png", 5,
           "IDRiD fundus photographs, one per severity grade")
    _strip([FIGS / "stages" / f"{k}.jpg" for k, _, _ in STAGES], [t for _, t, _ in STAGES],
           "preprocessing_stages.png", 5, "Classical preprocessing stages on one image (grade 3)")
    cams = [c for c in cam_index if c["correct"]][:5]
    _strip([RESULTS / "gradcam" / f"{c['file']}_cam.jpg" for c in cams],
           [f"{NAMES[c['true']]} ({c['confidence']:.0%})" for c in cams], "gradcam_examples.png", 5,
           "Grad-CAM: where the deployed model looks (correct test predictions)")

    import torch

    test = best["test"]["idrid"]
    summary = {
        "generated": date.today().isoformat(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        "class_names": NAMES,
        "datasets": datasets,
        "models": order,
        "stages": [{"key": k, "title": t, "text": d} for k, t, d in STAGES],
        "best_model": {
            "name": best_name, "label": best["label"],
            "selection_rule": (
                "Highest out-of-fold quadratic weighted kappa in 5-fold cross-validation on the 413 "
                "official IDRiD training images. The test set played no part in the choice."
                if "cv" in best else
                "Highest quadratic weighted kappa on the IDRiD validation split (83 images held out "
                "from the official training set). The test set played no part in the choice."),
            "val_qwk": best["val"]["idrid"]["qwk"],
            "evaluated_on": f"IDRiD official test set ({test['n']} images)",
            "headline": {k: test[k] for k in HEADLINE}, "ci95": test["ci95"],
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Deployed model: {best['label']} [{best_name}]  "
          f"val QWK {best['val']['idrid']['qwk']:.3f}  test QWK {test['qwk']:.3f}  "
          f"test accuracy {test['accuracy']:.3f}")
    print(f"Wrote {RESULTS / 'summary.json'}")
    return summary


if __name__ == "__main__":
    build_report()
