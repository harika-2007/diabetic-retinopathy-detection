"""Results dashboard.

    streamlit run dashboard/app.py

Reads everything from ``results/`` (written by ``python -m src.pipeline``) and
loads ``models/best_model.pt`` for the live demo.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import Config  # noqa: E402

RESULTS = Path(Config.RESULTS_DIR)
NAMES = Config.CLASS_NAMES

# Palette: one hue per model family, one blue ramp for magnitude, neutral ink for text.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE_RAMP = [[0.0, "#f1f6fd"], [0.25, "#b7d3f6"], [0.5, "#5598e7"], [0.75, "#1c5cab"], [1.0, "#0d366b"]]
FAMILY_COLOR = {"classical": ORANGE, "deep": BLUE}
FAMILY_NAME = {"classical": "Classical ML", "deep": "Deep learning"}

st.set_page_config(page_title="Diabetic Retinopathy Detection - Results", page_icon="👁️", layout="wide")


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
@st.cache_data
def load_results():
    summary = json.loads((RESULTS / "summary.json").read_text())
    runs = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "metrics").glob("*.json")}
    return summary, runs


@st.cache_data
def load_predictions(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / "predictions" / f"{name}_idrid_test.csv")


@st.cache_resource
def load_predictor():
    from src.inference.predictor import Predictor

    return Predictor()


def get_api_base_url() -> str:
    """Return configured FastAPI backend URL from env or Streamlit secrets, or empty string."""
    url = os.environ.get("API_BASE_URL", "").strip()
    if not url:
        try:
            url = str(st.secrets.get("API_BASE_URL", "")).strip()
        except Exception:
            url = ""
    return url.rstrip("/")


def predict_via_api(api_url: str, data: bytes, filename: str, explain: bool = True) -> dict:
    """Send an image upload to the FastAPI ``POST /predict`` endpoint."""
    endpoint = f"{api_url}/predict"
    try:
        resp = requests.post(
            endpoint,
            params={"explain": "true" if explain else "false"},
            files={"file": (filename, data, "application/octet-stream")},
            timeout=90,
        )
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The inference backend timed out. If it is hosted on a free-tier instance, "
            "it may still be waking up—please try again in a few seconds."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Unable to reach the inference backend: {exc}") from exc

    if resp.status_code != 200:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except ValueError:
            detail = resp.text[:300]
        if resp.status_code == 503:
            raise RuntimeError(f"Backend service is starting or model is unavailable ({detail or 'HTTP 503'}).")
        raise RuntimeError(f"Backend returned HTTP {resp.status_code}: {detail or 'Prediction failed.'}")

    try:
        return resp.json()
    except ValueError as exc:
        raise RuntimeError("Backend returned an invalid JSON response.") from exc


def _decode_b64_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def layout(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def tile(col, label: str, value: str, note: str = "") -> None:
    """Headline number with a plain-text note underneath."""
    col.metric(label, value)
    if note:
        col.caption(note)


def pct(x: float) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{100 * x:.1f}%"


def ci(m: dict, key: str, as_pct: bool = True) -> str:
    lo, hi = m["ci95"][key]
    return f"95% CI {100 * lo:.0f}-{100 * hi:.0f}%" if as_pct else f"95% CI {lo:.2f}-{hi:.2f}"


if not (RESULTS / "summary.json").exists():
    st.title("Diabetic Retinopathy Detection")
    st.error("No results found. Run `python -m src.pipeline` to download the data, train the models "
             "and generate `results/summary.json`, then reload this page.")
    st.stop()

summary, runs = load_results()
best_name = summary["best_model"]["name"]
best = runs[best_name]
best_test = best["test"]["idrid"]
order = [n for n in summary["models"] if n in runs]

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["Overview", "Data", "Classical pipeline", "Model comparison", "Deployed model",
         "Explainability", "Try it", "What was fixed"]
with st.sidebar:
    st.header("Diabetic Retinopathy Detection")
    # ?page=<section> deep-links to a section
    wanted = st.query_params.get("page", PAGES[0])
    page = st.radio("Section", PAGES, index=PAGES.index(wanted) if wanted in PAGES else 0,
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"Deployed model: **{best['label']}**")
    st.caption(f"Results generated {summary['generated']} on {summary['environment']['device']}.")
    if get_api_base_url():
        st.caption("Inference backend: **Connected via API_BASE_URL**")
    else:
        st.caption("Inference backend: **Not configured**")
    st.warning("Research prototype. Not a medical device; not for clinical decisions.", icon="⚠️")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview():
    st.title("Diabetic Retinopathy Detection")
    st.markdown(
        "Diabetic retinopathy (DR) is damage to the blood vessels of the retina caused by diabetes. "
        "It is graded on a five-step scale from **0 (no DR)** to **4 (proliferative DR)**, and catching "
        "it at grade 2 or above is what triggers referral to an eye specialist. This project trains "
        "models that grade a retinal photograph automatically and compares a **classical** image-"
        "processing pipeline against **deep learning**.")

    st.subheader(f"Headline: {best['label']}")
    st.caption(f"All numbers below are on the {summary['best_model']['evaluated_on']}, "
               "which no model saw during training or model selection.")
    c = st.columns(4)
    tile(c[0], "Exact-grade accuracy", pct(best_test["accuracy"]), ci(best_test, "accuracy"))
    tile(c[1], "Quadratic weighted kappa", f"{best_test['qwk']:.2f}", ci(best_test, "qwk", False))
    tile(c[2], "Referable-DR AUC", f"{best_test['referable_auc']:.2f}", ci(best_test, "referable_auc", False))
    tile(c[3], "Within one grade", pct(best_test["within_one_accuracy"]), "off by at most one step")

    if "cv" in best:
        o = best["cv"]["oof"]
        st.info(f"Independent check: {best['ensemble']}-fold cross-validation on the 413 training images gives "
                f"{pct(o['accuracy'])} accuracy, QWK {o['qwk']:.2f} and referable-DR AUC {o['referable_auc']:.2f}. "
                "See *Deployed model* for the comparison.")
    base = best_test["majority_baseline_accuracy"]
    st.markdown(f"""
**How to read these numbers**

- **Exact-grade accuracy** is the share of test images given exactly the right grade out of five.
  Always guessing the most common grade would score {pct(base)}, so that is the floor to beat.
- **Quadratic weighted kappa (QWK)** is the standard metric for DR grading. It measures agreement with
  the expert graders, corrected for chance, and penalises a 0-vs-4 mistake far more than a 2-vs-3 one.
  0 is chance, 1 is perfect; values around 0.8 are commonly quoted for agreement between human graders.
- **Referable-DR AUC** scores the screening question "is this grade 2 or worse?". It is the probability
  that a random referable eye gets a higher score than a random non-referable one (0.5 = coin flip).
  At the default threshold the model catches **{pct(best_test['referable_sensitivity'])}** of referable eyes
  (sensitivity) and clears **{pct(best_test['referable_specificity'])}** of non-referable ones (specificity).
- **The 95% intervals are wide** because the test set has only {best_test['n']} images. Differences between
  models that sit inside each other's intervals are not established.
""")

    st.subheader("What the project contains")
    a, b, c = st.columns(3)
    a.markdown("**1. Data**\n\nIDRiD (516 expert-graded images, official train/test split) is the benchmark. "
               "APTOS 2019 (3,662 images) is used as extra pre-training data.")
    b.markdown("**2. Two approaches**\n\n*Classical:* handcrafted features (wavelets, matched filters, Gabor, "
               "K-means) into SVM and KNN.\n\n*Deep:* a small CNN from scratch, and ImageNet-pretrained "
               "MobileNetV2 / EfficientNet-B0.")
    c.markdown("**3. Deployment**\n\nThe selected model is served by a FastAPI endpoint and this dashboard "
               "(see *Try it*), both packaged in one Docker image.")


def page_data():
    st.title("Data")
    st.markdown(
        "**IDRiD** (Indian Diabetic Retinopathy Image Dataset) supplies 516 fundus photographs graded by "
        "ophthalmologists, with an official 413 / 103 train / test split. 83 of the training images are "
        "held out as a validation set for choosing checkpoints and models. **APTOS 2019** is a larger, "
        "lower-resolution set from a different camera population.")

    dataset = st.radio("Dataset", [d for d in ("idrid", "aptos") if d in summary["datasets"]],
                       format_func=lambda d: {"idrid": "IDRiD", "aptos": "APTOS 2019"}[d], horizontal=True)
    counts = summary["datasets"][dataset]
    fig = go.Figure()
    for split, color in (("train", BLUE), ("val", ORANGE), ("test", AQUA)):
        fig.add_bar(name={"train": "Train", "val": "Validation", "test": "Test"}[split], x=NAMES, y=counts[split],
                    marker=dict(color=color, line=dict(color=SURFACE, width=2)),
                    text=counts[split], textposition="outside",
                    hovertemplate="%{x}<br>%{y} images<extra>%{fullData.name}</extra>")
    layout(fig, 380, barmode="group", bargap=0.25, yaxis_title="Images")
    show(fig)
    total = np.sum([counts[s] for s in counts], axis=0)
    st.markdown(
        f"**What this shows.** The grades are far from balanced: *{NAMES[int(np.argmin(total))]}* has only "
        f"{int(total.min())} images in total against {int(total.max())} for *{NAMES[int(np.argmax(total))]}*. "
        "A model can score well on accuracy while ignoring the rare grades, which is why the results pages "
        "report balanced accuracy, macro-F1 and per-grade recall, and why training weights rare grades more heavily.")

    st.subheader("One example per grade (IDRiD)")
    cols = st.columns(5)
    captions = ["Healthy retina.", "A few microaneurysms (tiny red dots).",
                "More haemorrhages, hard exudates (yellow deposits).",
                "Extensive haemorrhages in all quadrants.", "New, fragile vessels grow; risk of bleeding."]
    for g, col in enumerate(cols):
        col.image(str(RESULTS / "figures" / "samples" / f"grade{g}_0.jpg"), use_container_width=True)
        col.markdown(f"**Grade {g}: {NAMES[g]}**")
        col.caption(captions[g])
    st.markdown(
        "**What this shows.** The differences between neighbouring grades are small and local: a handful of "
        "dots a few pixels wide separate grade 0 from grade 1. That is why the images are processed at "
        "448 px rather than the usual 224 px, and why *Mild* is the hardest grade for every model.")


def page_classical():
    st.title("Classical pipeline")
    st.markdown(
        "The original notebook ran each image through a chain of filters and then gave **all 1,728,000 "
        "pixels** to an SVM. The rebuilt pipeline keeps every stage but summarises each one with a few "
        "statistics, giving a vector of 76 interpretable numbers per image.")
    stages = summary["stages"]
    for row in (stages[:5], stages[5:]):
        cols = st.columns(5)
        for s, col in zip(row, cols):
            col.image(str(RESULTS / "figures" / "stages" / f"{s['key']}.jpg"), use_container_width=True)
            col.markdown(f"**{s['title']}**")
            col.caption(s["text"])

    svm = runs.get("classical_svm")
    if not svm:
        return
    st.subheader("Which handcrafted features separate the grades?")
    top = pd.DataFrame(svm["top_features"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["f_score"], y=top["feature"], orientation="h", marker_color=ORANGE,
                           hovertemplate="%{y}<br>F = %{x:.1f}<extra></extra>"))
    layout(fig, 460, xaxis_title="ANOVA F-score across the five grades (higher = more discriminative)")
    show(fig)
    st.markdown(
        "**What this shows.** Each bar is one feature's F-score: how much its average differs between grades "
        "relative to its spread within a grade. Features named `bright_*` count bright blobs left by the "
        "top-hat transform (exudate candidates), `dark_*` count dark blobs (haemorrhage candidates), "
        "`wav_*` are wavelet detail energies and `gabor_*` texture energies. The ranking confirms that the "
        "lesion-candidate and fine-texture features carry the signal, which matches how clinicians grade.")

    st.subheader("Cross-validation versus the held-out test set")
    rows = []
    for n in ("classical_svm", "classical_knn"):
        if n in runs:
            r, t = runs[n], runs[n]["test"]["idrid"]
            rows.append({"Model": r["label"], "Tuned parameters": str(r["cv"]["best_params"]),
                         "5-fold CV QWK": f"{r['cv']['qwk_mean']:.2f} ± {r['cv']['qwk_std']:.2f}",
                         "Test QWK": f"{t['qwk']:.2f}", "Test accuracy": pct(t["accuracy"]),
                         "Referable AUC": f"{t['referable_auc']:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown(
        "**What this shows.** Hyper-parameters were tuned by 5-fold cross-validation on the 413 training "
        "images, with feature scaling re-fitted inside each fold. The test score is lower than the "
        "cross-validated one: tuning on a small set is optimistic, and the test set is small enough "
        "(103 images) to move several points by chance. Handcrafted features give a real but limited "
        "signal; the deep models on the next page do better.")


def page_comparison():
    st.title("Model comparison")
    st.caption("IDRiD official test set, 103 images. No model saw these images during training, tuning or selection.")
    metric = st.radio("Metric", ["qwk", "accuracy", "macro_f1", "balanced_accuracy", "referable_auc"],
                      format_func=lambda k: {"qwk": "Quadratic weighted kappa", "accuracy": "Accuracy",
                                             "macro_f1": "Macro F1", "balanced_accuracy": "Balanced accuracy",
                                             "referable_auc": "Referable-DR AUC"}[k], horizontal=True)
    ranked = sorted(order, key=lambda n: runs[n]["test"]["idrid"][metric])
    fig = go.Figure()
    for fam in ("classical", "deep"):
        names = [n for n in ranked if runs[n]["family"] == fam]
        if not names:
            continue
        m = [runs[n]["test"]["idrid"] for n in names]
        vals = [x[metric] for x in m]
        fig.add_bar(
            name=FAMILY_NAME[fam], y=[runs[n]["label"] for n in names], x=vals, orientation="h",
            marker_color=FAMILY_COLOR[fam], width=0.6,
            error_x=dict(type="data", symmetric=False, color=INK, thickness=1.2, width=4,
                         array=[x["ci95"][metric][1] - x[metric] for x in m],
                         arrayminus=[x[metric] - x["ci95"][metric][0] for x in m]),
            customdata=[[x["ci95"][metric][0], x["ci95"][metric][1]] for x in m],
            hovertemplate="%{y}<br>%{x:.3f} (95% CI %{customdata[0]:.2f} to %{customdata[1]:.2f})<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=[runs[n]["label"] for n in ranked])
    if metric == "accuracy":
        fig.add_vline(x=best_test["majority_baseline_accuracy"], line=dict(color=MUTED, dash="dot", width=1),
                      annotation_text="always guess the commonest grade", annotation_font_color=MUTED)
    if metric == "referable_auc":
        fig.add_vline(x=0.5, line=dict(color=MUTED, dash="dot", width=1), annotation_text="chance",
                      annotation_font_color=MUTED)
    layout(fig, 90 + 52 * len(ranked), xaxis=dict(range=[min(0, min(runs[n]["test"]["idrid"]["ci95"][metric][0]
                                                              for n in ranked)) - 0.02, 1.0]))
    show(fig)
    st.markdown(
        "**How to read it.** Each bar is one model's score; the black whisker is its 95% bootstrap confidence "
        "interval (the range the score would plausibly fall in on a different sample of 103 test images). "
        "Where two whiskers overlap heavily, the data cannot tell those models apart.")

    table = pd.DataFrame([{
        "Model": runs[n]["label"] + (" ★" if n == best_name else ""),
        "Family": FAMILY_NAME[runs[n]["family"]],
        "Trained on": runs[n]["train_data"],
        "Accuracy": runs[n]["test"]["idrid"]["accuracy"], "Balanced acc.": runs[n]["test"]["idrid"]["balanced_accuracy"],
        "Macro F1": runs[n]["test"]["idrid"]["macro_f1"], "QWK": runs[n]["test"]["idrid"]["qwk"],
        "Referable AUC": runs[n]["test"]["idrid"]["referable_auc"],
        "Val QWK": runs[n].get("val", {}).get("idrid", {}).get("qwk", np.nan),
    } for n in order])
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns[3:]}, na_rep="-"),
                 hide_index=True, use_container_width=True)
    st.caption("★ deployed model. " + summary["best_model"]["selection_rule"])

    st.subheader("What the comparison says")
    cls = [runs[n]["test"]["idrid"]["qwk"] for n in order if runs[n]["family"] == "classical"]
    scratch, zero = runs.get("custom_cnn"), [runs[n] for n in order if n.endswith("_aptos_pre")]
    lines = [f"- **The deployed model reaches QWK {best_test['qwk']:.2f}** and {pct(best_test['accuracy'])} "
             f"exact-grade accuracy, against {pct(best_test['majority_baseline_accuracy'])} for always guessing "
             "the commonest grade."]
    if cls:
        lines.append(f"- **Classical features carry real but limited signal**: the best classical model scores "
                     f"QWK {max(cls):.2f}. It needs no GPU and its inputs are interpretable, but it cannot match "
                     "learned features.")
    if scratch:
        lines.append(f"- **Training a CNN from scratch on 330 images does not work well** (QWK "
                     f"{scratch['test']['idrid']['qwk']:.2f}). This is the original notebook's architecture; there is "
                     "simply too little data to learn visual features from nothing.")
    lines.append("- **Transfer learning is what makes the small dataset usable**: the same amount of IDRiD data "
                 "goes much further when the network starts from ImageNet features.")
    pairs = [(runs[f"{a}"], runs[f"{a}_aptos_ft"]) for a in ("mobilenet_v2", "efficientnet_b0")
             if a in runs and f"{a}_aptos_ft" in runs]
    ens = [n for n in ("effb0_cv5", "effb0_aptos_cv5", "effb0_aptoshr_cv5") if n in runs]
    if len(ens) >= 2:
        steps = "; ".join(f"{runs[n]['label']}: {runs[n]['cv']['oof']['qwk']:.3f} cross-validated, "
                          f"{runs[n]['test']['idrid']['qwk']:.2f} on test" for n in ens)
        lines.append(f"- **Pre-training on APTOS helps, most at full resolution.** Compared fairly, as 5-fold "
                     f"EfficientNet-B0 ensembles scored on all 413 training images (QWK): {steps}. Both estimates "
                     "rise together. 224 px images are too coarse to show microaneurysms; at 448 px the "
                     "pre-trained network has already learnt the lesions that IDRiD grades depend on.")
    if pairs:
        deltas = ", ".join(f"{p[0]['label']} {p[0]['test']['idrid']['qwk']:.2f} to {p[1]['test']['idrid']['qwk']:.2f}"
                           for p in pairs)
        lines.append(f"- **Single models are too noisy to show this.** For one model each, adding 224 px APTOS "
                     f"pre-training changed test QWK from {deltas}: changes in both directions, all inside the "
                     "confidence intervals. That is why the final comparison uses cross-validated ensembles.")
    if "cv" in best:
        single = best["cv"]["single_model_test_qwk"]["mean"]
        member = [f["test_qwk"] for f in best["cv"]["folds"]]
        if best_test["qwk"] - single >= 0.02:
            lines.append(f"- **Averaging five models beats a typical one**: the deployed ensemble's members average "
                         f"test QWK {single:.2f} alone and reach {best_test['qwk']:.2f} together.")
        else:
            lines.append(f"- **Averaging adds stability rather than accuracy here**: the five members score test QWK "
                         f"{min(member):.2f}-{max(member):.2f} alone and {best_test['qwk']:.2f} together. The ensemble "
                         "is as good as a typical member without depending on which single model happened to be "
                         "picked.")
    if zero:
        z = max(zero, key=lambda r: r["test"]["idrid"]["qwk"])
        lines.append(f"- **Models do not transfer across datasets for free**: {z['label']} scores QWK "
                     f"{z['test']['aptos']['qwk']:.2f} on its own APTOS test split but {z['test']['idrid']['qwk']:.2f} "
                     "on IDRiD images it never saw. Different cameras, resolution and grading habits shift the "
                     "data; a deployed model must be validated on images from the clinic that will use it.")
    st.markdown("\n".join(lines))


def page_cv_section():
    cv = best["cv"]
    oof = cv["oof"]
    k = best["ensemble"]
    st.subheader("Validation: cross-validation against the test set")
    st.markdown(
        f"The 413 official training images were split into {k} folds. {k} models were trained, each on "
        f"{k - 1} folds with a fixed schedule, and each image was then graded by the one model that never saw "
        "it. Those *out-of-fold* predictions are an independent estimate of performance. The deployed "
        f"system averages the {k} models; that ensemble was scored once on the 103 official test images.")
    keys = [("accuracy", "Accuracy", True), ("balanced_accuracy", "Balanced accuracy", True),
            ("macro_f1", "Macro F1", False), ("qwk", "Quadratic weighted kappa", False),
            ("referable_auc", "Referable-DR AUC", False), ("referable_sensitivity", "Referable sensitivity", True),
            ("referable_specificity", "Referable specificity", True)]

    def cell(m, key, as_pct):
        lo, hi = m["ci95"][key]
        if as_pct:
            return f"{100 * m[key]:.1f}% ({100 * lo:.0f}-{100 * hi:.0f})"
        return f"{m[key]:.2f} ({lo:.2f}-{hi:.2f})"

    st.dataframe(pd.DataFrame([{"Metric": label,
                                f"Cross-validation, {oof['n']} images": cell(oof, key, as_pct),
                                f"Test set, {best_test['n']} images": cell(best_test, key, as_pct)}
                               for key, label, as_pct in keys]), hide_index=True, use_container_width=True)
    st.caption("Point estimate with its 95% bootstrap interval in brackets.")

    folds = pd.DataFrame(cv["folds"])
    names = [f"Model {i}" for i in folds["fold"]]
    left, right = st.columns([1.3, 1])
    with left:
        fig = go.Figure()
        fig.add_bar(name="On its held-out fold", x=names, y=folds["val_qwk"],
                    marker=dict(color=BLUE, line=dict(color=SURFACE, width=2)),
                    text=[f"{v:.2f}" for v in folds["val_qwk"]], textposition="outside",
                    hovertemplate="%{x}<br>QWK on its held-out fold %{y:.3f}<extra></extra>")
        fig.add_bar(name="Alone on the test set", x=names, y=folds["test_qwk"],
                    marker=dict(color=ORANGE, line=dict(color=SURFACE, width=2)),
                    text=[f"{v:.2f}" for v in folds["test_qwk"]], textposition="outside",
                    hovertemplate="%{x}<br>QWK alone on the test set %{y:.3f}<extra></extra>")
        fig.add_hline(y=best_test["qwk"], line=dict(color=INK, dash="dot", width=1),
                      annotation_text=f"ensemble on test: {best_test['qwk']:.2f}", annotation_font_color=INK,
                      annotation_position="bottom left")
        layout(fig, 360, barmode="group", yaxis=dict(range=[0, 1.08], title="Quadratic weighted kappa"))
        show(fig)
    with right:
        single = cv["single_model_test_qwk"]
        gap = oof["qwk"] - best_test["qwk"]
        if gap >= 0.03:
            agreement = (f"a gap of {gap:.2f}. Every model in this project scores lower on the official test "
                         "images than on held-out training images, which points to the test set being somewhat "
                         "harder rather than to one model overfitting. The test figure is the one to quote.")
        else:
            agreement = ("essentially the same. Two independent estimates landing together is the strongest "
                         "evidence here that the number is real.")
        st.markdown(
            f"**How to read it.** Each pair of bars is one of the {k} models: blue is its score on the fold it "
            "never trained on, orange its score alone on the test set. The dotted line is the ensemble.\n\n"
            f"- **Stability:** fold QWK is {cv['fold_val_qwk']['mean']:.2f} ± {cv['fold_val_qwk']['std']:.2f} "
            "across folds, so the result does not hinge on one lucky split.\n"
            f"- **Ensembling:** a single model averages QWK {single['mean']:.2f} on the test set; averaging all "
            f"{k} gives {best_test['qwk']:.2f}.\n"
            f"- **Agreement:** cross-validated QWK is {oof['qwk']:.2f} and test QWK is {best_test['qwk']:.2f}: "
            + agreement)


def page_deployed():
    st.title(f"Deployed model: {best['label']}")
    st.markdown(best.get("description", ""))
    p = best["params"]
    c = st.columns(4)
    n_models = f" ({best['ensemble']} models)" if "ensemble" in best else ""
    c[0].metric("Parameters" + n_models, f"{p['n_parameters'] / 1e6:.1f} M")
    c[1].metric("Input size", f"{p['image_size']} px")
    c[2].metric("Training time" + n_models, f"{best['train_seconds'] / 60:.1f} min")
    c[3].metric("Checkpoint", f"{best['checkpoint_mb']:.0f} MB")

    if "cv" in best:
        page_cv_section()

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = np.array(best_test["confusion_matrix"])
        share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        fig = go.Figure(go.Heatmap(
            z=share, x=NAMES, y=NAMES, colorscale=BLUE_RAMP, zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
            text=cm, texttemplate="%{text}", customdata=cm,
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{customdata} images (%{z:.0%} of this true grade)<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="True grade")
        fig.update_xaxes(title="Predicted grade", side="bottom")
        layout(fig, 420)
        show(fig)
        st.markdown(
            "**How to read it.** Each row is a true grade and each column a predicted grade; the number is how "
            "many test images landed there and the shade is the share of that row. The diagonal is correct. "
            "Mistakes cluster next to the diagonal, meaning the model usually misses by one grade, which QWK "
            "forgives more than accuracy does.")
    with right:
        st.subheader("Per-grade precision and recall")
        pc = pd.DataFrame(best_test["per_class"])
        fig = go.Figure()
        for key, color, label in (("precision", BLUE, "Precision"), ("recall", ORANGE, "Recall")):
            fig.add_bar(name=label, x=pc["name"], y=pc[key],
                        marker=dict(color=color, line=dict(color=SURFACE, width=2)),
                        text=[f"{v:.0%}" for v in pc[key]], textposition="outside",
                        customdata=pc["support"],
                        hovertemplate="%{x}<br>" + label + " %{y:.0%}<br>%{customdata} test images<extra></extra>")
        layout(fig, 420, barmode="group", yaxis=dict(range=[0, 1.15], tickformat=".0%"))
        show(fig)
        worst = pc.loc[pc["recall"].idxmin()]
        why = {
            "No DR": "Healthy eyes called diseased are false alarms; they cost a clinic visit rather than sight.",
            "Mild": "Mild DR is defined by a few microaneurysms only a few pixels wide and has the fewest training images.",
            "Moderate": "Moderate DR sits between two neighbours, so it loses images to both sides.",
            "Severe": "Severe and moderate DR differ in the extent of the same lesions, not their kind.",
            "Proliferative": "Proliferative DR is defined by fine new vessels, which are hard to see at this resolution, "
                             "so many of these eyes are graded one or two steps too low. For a screening tool this is "
                             "the costliest kind of miss, although those eyes are still flagged as referable when the "
                             "prediction is grade 2 or 3.",
        }[worst["name"]]
        st.markdown(
            "**How to read it.** *Recall* is the share of images of a grade that the model found; *precision* "
            "is the share of its calls for that grade that were right. "
            f"The weakest grade is **{worst['name']}** (recall {worst['recall']:.0%} on {worst['support']} test "
            f"images). {why} With so few test images per grade, each bar carries an uncertainty of tens of points.")

    left, right = st.columns(2)
    with left:
        st.subheader("Screening view: referable DR (grade 2+)")
        roc = best_test["referable_roc"]
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dot", width=1),
                        name="Chance", hoverinfo="skip")
        fig.add_scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=BLUE, width=2),
                        name=f"Model (AUC {best_test['referable_auc']:.2f})",
                        hovertemplate="False-positive rate %{x:.0%}<br>Sensitivity %{y:.0%}<extra></extra>")
        fig.add_scatter(x=[1 - best_test["referable_specificity"]], y=[best_test["referable_sensitivity"]],
                        mode="markers", marker=dict(color=ORANGE, size=11, line=dict(color=SURFACE, width=2)),
                        name="Default threshold (0.5)",
                        hovertemplate="False-positive rate %{x:.0%}<br>Sensitivity %{y:.0%}<extra></extra>")
        layout(fig, 400, xaxis=dict(title="False-positive rate (1 - specificity)", tickformat=".0%"),
               yaxis=dict(title="Sensitivity", tickformat=".0%"))
        show(fig)
        st.markdown(
            "**How to read it.** The curve traces every possible alarm threshold: moving right flags more eyes, "
            "catching more disease (up) at the price of more false alarms (right). A perfect screen hugs the "
            f"top-left corner. The dot is where the model sits by default: it catches "
            f"{pct(best_test['referable_sensitivity'])} of referable eyes and wrongly flags "
            f"{pct(1 - best_test['referable_specificity'])} of the others.")
    with right:
        st.subheader("Training curves")
        h = best["history"]
        ep = list(range(1, len(h["train_loss"]) + 1))
        curves = ["Loss", "Accuracy"] + (["Validation QWK"] if "val_qwk" in h else [])
        which = st.radio("Curve", curves, horizontal=True, label_visibility="collapsed")
        fig = go.Figure()
        if which == "Validation QWK":
            fig.add_scatter(x=ep, y=h["val_qwk"], mode="lines", name="Validation QWK", line=dict(color=ORANGE, width=2))
        else:
            k = which.lower()
            fig.add_scatter(x=ep, y=h[f"train_{k}"], mode="lines", name="Training", line=dict(color=BLUE, width=2))
            fig.add_scatter(x=ep, y=h[f"val_{k}"], mode="lines", name="Validation", line=dict(color=ORANGE, width=2))
        if "cv" not in best:
            fig.add_vline(x=p["best_epoch"], line=dict(color=MUTED, dash="dot", width=1),
                          annotation_text="checkpoint kept", annotation_font_color=MUTED)
        layout(fig, 360, xaxis_title="Epoch", hovermode="x unified")
        show(fig)
        if "cv" in best:
            st.markdown(
                f"**How to read it.** Curves are averaged over the {best['ensemble']} cross-validation models. "
                "Training loss falls steadily; the validation curve (each model's held-out fold) improves for the "
                "first epochs and then flattens, which is where extra training stops paying off. Every model is "
                f"trained for a fixed {p['epochs_run']} epochs and its final weights are used: nothing is picked by "
                "looking at validation scores, so the cross-validation estimate is not flattered by selection. "
                "(Training loss can sit above validation loss because augmentation and label smoothing apply to "
                "training only.)")
        else:
            st.markdown(
                "**How to read it.** Training loss falls steadily, while the validation curves stop improving after "
                "a few epochs and then only wobble: from there on the network is fitting its training images rather "
                f"than learning anything general. The dotted line marks epoch {p['best_epoch']}, the checkpoint with "
                "the best validation QWK, which is the one that was saved and tested. The validation curve is jagged "
                "because it is computed on only 83 images.")


def page_explain():
    st.title("Explainability: where does the model look?")
    st.markdown(
        "**Grad-CAM** colours the regions of the image that pushed the model towards its predicted grade "
        "(red = strongest influence). It is a sanity check, not a diagnosis: a trustworthy grader should "
        "light up on lesions (haemorrhages, exudates, abnormal vessels), not on the image border or the "
        "optic disc.")
    index = json.loads((RESULTS / "gradcam" / "index.json").read_text())
    view = st.radio("Show", ["Correct predictions", "Mistakes"], horizontal=True)
    items = [i for i in index if i["correct"] == (view == "Correct predictions")]
    if not items:
        st.info("No examples in this group.")
    for start in range(0, len(items), 3):
        for item, col in zip(items[start:start + 3], st.columns(3)):
            a, b = col.columns(2)
            a.image(str(RESULTS / "gradcam" / f"{item['file']}_image.jpg"), use_container_width=True)
            b.image(str(RESULTS / "gradcam" / f"{item['file']}_cam.jpg"), use_container_width=True)
            mark = "✅" if item["correct"] else "❌"
            col.markdown(f"{mark} True **{NAMES[item['true']]}** · predicted **{NAMES[item['pred']]}** "
                         f"({item['confidence']:.0%} confident)")
    st.markdown(
        "**What to look for.** On higher-grade cases the heat tends to sit on or near exudate clusters and "
        "haemorrhages, which is the behaviour one wants. It is not perfectly clean: some maps also light up "
        "patches with no visible lesion or the edge of the field of view, a sign that with only 330 training "
        "images the model has also picked up cues that are not pathology. On *No DR* images there is no lesion "
        "to find, so the map is arbitrary and should not be over-read. The *Mistakes* view shows the most "
        "confident errors; most are neighbouring grades. The map is computed on a coarse 14 x 14 grid, so it "
        "localises regions, not individual microaneurysms.")


def page_try():
    st.title("Try it")
    st.markdown("Upload a retinal fundus photograph (JPEG or PNG). The model grades it and shows the Grad-CAM map.")
    st.warning("Research prototype trained on a few hundred images. It is not a medical device and must not "
               "be used to make clinical decisions.", icon="⚠️")

    api_url = get_api_base_url()
    allow_local = os.environ.get("DR_ALLOW_LOCAL_FALLBACK") == "1"
    predictor = None
    if not api_url:
        if allow_local:
            try:
                predictor = load_predictor()
            except FileNotFoundError as e:
                st.error(str(e))
                return
        else:
            st.error(
                "Inference backend is unavailable: `API_BASE_URL` is not configured. "
                "Set `API_BASE_URL` in your environment variables or Streamlit Secrets to connect to the FastAPI backend."
            )
            return

    samples = sorted((RESULTS / "gradcam").glob("*_image.jpg"))
    choice = st.selectbox("...or pick a test-set example", ["(none)"] + [s.name.replace("_image.jpg", "") for s in samples])
    upload = st.file_uploader("Fundus image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if upload:
        data = upload.getvalue()
        filename = upload.name or "upload.jpg"
    elif choice != "(none)":
        sample_path = RESULTS / "gradcam" / f"{choice}_image.jpg"
        data = sample_path.read_bytes()
        filename = sample_path.name
    else:
        return

    if len(data) > 25 * 1024 * 1024:
        st.error("Image is larger than the 25 MB upload limit.")
        return

    if api_url:
        try:
            with st.spinner("Grading image via backend API (cold starts may take up to ~60s)..."):
                res = predict_via_api(api_url, data, filename, explain=True)
        except RuntimeError as e:
            st.error(f"Backend error: {e}")
            return
        cropped_img = _decode_b64_image(res["cropped_png_base64"]) if res.get("cropped_png_base64") else Image.open(io.BytesIO(data))
        heatmap_img = _decode_b64_image(res["heatmap_png_base64"]) if res.get("heatmap_png_base64") else None
    else:
        from src.inference.predictor import InvalidImageError

        try:
            res = predictor.predict(data, explain=True)
        except InvalidImageError as e:
            st.error(str(e))
            return
        cropped_img = res["cropped"]
        heatmap_img = res["heatmap"]

    for w in res["warnings"]:
        st.error(w, icon="🚫")
    a, b, c = st.columns([1, 1, 1.2])
    a.image(cropped_img, caption="Preprocessed input", use_container_width=True)
    if heatmap_img is not None:
        b.image(heatmap_img, caption="Grad-CAM for the predicted grade", use_container_width=True)
    else:
        b.info("Grad-CAM explanation unavailable for this response.")
    with c:
        tile(st, "Predicted grade", f"{res['grade']} - {res['label']}", f"{res['confidence']:.0%} confidence")
        st.metric("Probability of referable DR (grade 2+)", f"{res['referable_probability']:.0%}")
        probs = res["probabilities"]
        fig = go.Figure(go.Bar(x=list(probs.values()), y=list(probs.keys()), orientation="h", marker_color=BLUE,
                               text=[f"{v:.0%}" for v in probs.values()], textposition="outside",
                               hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        layout(fig, 230, xaxis=dict(range=[0, 1.15], tickformat=".0%"))
        show(fig)
    st.info(res["advice"])
    st.caption("The bars are the model's probability for each grade. A flat spread means the model is unsure; "
               "treat such a result as 'ungradable' rather than trusting the top bar.")


def page_fixed():
    st.title("What was fixed")
    st.markdown(
        "The repository started as two exploratory notebooks refactored into modules that had never been "
        "run. This page records what was found and what replaced it, so the headline numbers can be trusted.")
    svm = runs.get("classical_svm", {}).get("test", {}).get("idrid")
    rows = [
        ("\"SVM 96.6%, KNN 94.4% accuracy\" on DIARETDB1",
         "Scored on all 89 images **including the 30 it was trained on**, with 84 of 89 labelled positive. "
         "Always answering \"DR\" scores 84/89 = 94.4%, exactly the KNN figure. The numbers measured class "
         "imbalance, not skill.",
         "Official IDRiD train/test split, 5-fold CV for tuning, chance-corrected metrics with confidence "
         f"intervals." + (f" Honest classical result: QWK {svm['qwk']:.2f}." if svm else "")),
        ("Deep model \"training in progress\"",
         "The loop trained on **one batch per 'epoch'**, was interrupted after 7 steps at about 31% test accuracy, "
         "applied a softmax and then a loss that expects raw logits, and validated on the test set.",
         "Full-epoch PyTorch trainer with a separate validation split, class weighting, augmentation, early "
         "stopping and checkpointing."),
        ("Result figures in `assets/screenshots`",
         "The training curves, confusion matrix and \"dataset samples\" were **synthetic drawings**, not outputs "
         "of any model or dataset.", "Replaced by figures generated from the real runs."),
        ("No data, no trained model", "The repo shipped without datasets or weights, so nothing could run.",
         "`python -m src.pipeline` downloads open mirrors, verifies and prepares them, trains and evaluates."),
        ("Classical preprocessing code",
         "\"Adaptive\" equalisation was global; the wavelet step was a no-op (transform then exact inverse); "
         "filter outputs were clipped to 8 bits; K-means grouped three neighbouring grey pixels as one RGB pixel; "
         "the SVM was fed 1.7 million raw pixels per image.",
         "CLAHE, wavelet denoising, float filter responses, correct K-means, and 76 summary features."),
        ("Package could not be imported",
         "Core dependencies were commented out of `requirements.txt`; importing the classical models pulled in "
         "TensorFlow; the IDRiD loader crashed on a missing attribute; notebook 05 was invalid JSON; all "
         "notebooks were git-ignored.", "Pinned requirements, lazy imports, unit tests, one working notebook."),
        ("No way to use a model", "No inference code, API or app.", "Predictor class, FastAPI service, this dashboard, Dockerfile."),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Original claim / state", "What was actually wrong", "Now"]),
                 hide_index=True, use_container_width=True, height=38 * len(rows) + 300,
                 column_config={c: st.column_config.TextColumn(width="large") for c in
                                ["What was actually wrong", "Now"]})
    st.subheader("Known limitations")
    st.markdown(f"""
- **Small test set.** {best_test['n']} images; every interval on this dashboard is wide. Only 5 test images are *Mild*.
- **One population, one camera.** IDRiD comes from a single Indian clinic. Performance on other cameras
  and populations is unknown and, per the cross-dataset result, likely lower.
- **Model selection is still noisy.** The candidates' validation scores are close; a different seed could pick a different winner.
- **Image-level grade only.** No lesion segmentation, no image-quality grading, no macular-edema grade.
- **Not clinically validated.** Regulatory-grade screening systems are trained on 100,000+ images and
  validated prospectively.
""")


{"Overview": page_overview, "Data": page_data, "Classical pipeline": page_classical,
 "Model comparison": page_comparison, "Deployed model": page_deployed, "Explainability": page_explain,
 "Try it": page_try, "What was fixed": page_fixed}[page]()
