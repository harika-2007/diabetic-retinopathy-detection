# Diabetic Retinopathy Detection

![Status](https://img.shields.io/badge/Status-Active-059669?style=flat)
![License](https://img.shields.io/badge/License-MIT-2563EB?style=flat)
![Last Updated](https://img.shields.io/badge/Last%20Updated-2026--11-6B7280?style=flat)

![Python](https://img.shields.io/badge/Python-0D9488?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-0D9488?style=flat&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-0D9488?style=flat&logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-0D9488?style=flat&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0D9488?style=flat&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-0D9488?style=flat&logo=streamlit&logoColor=white)

Grades diabetic retinopathy (DR) from retinal fundus photographs on the clinical 0-4 scale, comparing a
classical image-processing pipeline with deep learning, and serves the best model through a REST API
and an explanatory dashboard.

> Research and educational prototype. Not a medical device; not for clinical decisions.

## Results

All numbers are on the **official IDRiD test set (103 images)**, which no model saw during training,
tuning or model selection. Brackets are 95% bootstrap confidence intervals.

| Model | Trained on | Accuracy | Macro F1 | QWK | Referable-DR AUC |
|---|---|---|---|---|---|
| **EfficientNet-B0 5-fold ensemble, full-res APTOS pre-training** (deployed) | APTOS 448 px, then IDRiD | **68.0%** [59-77] | **0.55** | **0.80** [0.70-0.88] | **0.95** [0.90-0.98] |
| EfficientNet-B0 5-fold ensemble, APTOS 224 px pre-training | APTOS 224 px, then IDRiD | 68.0% [59-77] | 0.61 | 0.78 [0.67-0.86] | 0.95 [0.91-0.99] |
| EfficientNet-B0 5-fold ensemble | IDRiD | 62.1% | 0.50 | 0.66 | 0.94 |
| MobileNetV2 5-fold ensemble | IDRiD | 62.1% | 0.46 | 0.64 | 0.92 |
| EfficientNet-B0, APTOS pre-training + IDRiD (single model) | APTOS, then IDRiD | 63.1% [53-72] | 0.56 | 0.76 [0.65-0.84] | 0.95 [0.91-0.98] |
| MobileNetV2 | IDRiD | 58.3% | 0.39 | 0.74 [0.63-0.82] | 0.91 |
| EfficientNet-B0 | IDRiD | 57.3% | 0.49 | 0.69 [0.56-0.80] | 0.94 |
| MobileNetV2, APTOS pre-training + IDRiD | APTOS, then IDRiD | 67.0% | 0.50 | 0.67 [0.50-0.80] | 0.94 |
| EfficientNet-B0, full-res APTOS only (zero-shot on IDRiD) | APTOS 448 px | 43.7% | 0.40 | 0.70 | 0.91 |
| MobileNetV2, APTOS only (zero-shot on IDRiD) | APTOS | 44.7% | 0.37 | 0.62 | 0.88 |
| EfficientNet-B0, APTOS only (zero-shot on IDRiD) | APTOS | 45.6% | 0.40 | 0.61 | 0.89 |
| SVM on handcrafted features | IDRiD | 50.5% | 0.35 | 0.49 [0.33-0.63] | 0.83 |
| Custom CNN from scratch | IDRiD | 30.1% | 0.22 | 0.26 | 0.62 |
| KNN on handcrafted features | IDRiD | 33.0% | 0.24 | 0.09 | 0.66 |

Always predicting the most common grade scores 33.0% accuracy and QWK 0.

- **QWK** (quadratic weighted kappa) is the standard DR-grading metric: chance-corrected agreement with
  the expert graders, penalising far misses more than near ones.
- **Referable DR** is the screening question "grade 2 or worse?". The deployed model catches 86% of
  referable eyes at 90% specificity.
- **How the deployed model was validated.** The 413 training images were split into 5 folds and five
  models were trained, each on four folds with a fixed schedule (no early stopping, nothing tuned on
  the held-out fold). Each training image was then graded by the one model that never saw it. Those
  out-of-fold predictions give accuracy 72.4% [68-77], QWK 0.88 [0.85-0.91] and referable-DR AUC 0.98
  on 413 images, and fold QWK was 0.88 ± 0.03, so the result does not rest on one lucky split.
- **How it was chosen.** Four ensembles were compared by out-of-fold QWK only: full-res APTOS
  pre-training 0.882, 224 px APTOS pre-training 0.864, plain EfficientNet-B0 0.849, MobileNetV2 0.825.
  The winner was then scored once on the test set. The test set ranks the four in the same order
  (0.80, 0.78, 0.66, 0.64), which is good evidence that the gains are real and not selection luck.
- **What made the difference.** Pre-training on APTOS at 448 px, where microaneurysms are visible, rather
  than at 224 px. Each of the five member models alone scores test QWK 0.78-0.83; the earlier
  224 px members scored 0.63-0.74.
- With 103 test images the intervals are wide, and neighbouring models overlap. The gaps to the
  classical models and the from-scratch CNN are clear.
- The weakest grade is Proliferative (6 of 13 found exactly); the other 7 are graded 2 or 3, so they
  are still flagged as referable.

![Model comparison](assets/screenshots/model_comparison.png)

| | |
|---|---|
| ![Confusion matrix](assets/screenshots/confusion_matrix.png) | ![Training curves](assets/screenshots/training_curves.png) |

![Grad-CAM](assets/screenshots/gradcam_examples.png)

An earlier README quoted "SVM 96%, KNN 94%". Those figures came from scoring a model on its own
training images in a dataset that is 94% positive, and have been withdrawn.
[REPOSITORY_ANALYSIS.md](REPOSITORY_ANALYSIS.md) has the full audit.

## Quick start

```bash
git clone <repository-url>
cd Diabetic-Retinopathy-Detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# GPU build of PyTorch (optional; skip for CPU)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-dev.txt
```

The repository ships the deployed model (`models/best_model.pt`, a 41 MB five-model ensemble, via Git LFS) and the
evaluation outputs (`results/`), so the dashboard and API work straight after install.

### Dashboard

```bash
streamlit run dashboard/app.py          # http://localhost:8501
```

Eight sections: overview, data, classical pipeline, model comparison, deployed model, explainability
(Grad-CAM), a live "try it" uploader, and the audit of what was fixed. Each chart has a plain-language
note on how to read it. `?page=Model%20comparison` links straight to a section.

### API

```bash
uvicorn app.api:app --port 8000         # docs at http://localhost:8000/docs
curl -F "file=@eye.jpg" "http://localhost:8000/predict?explain=true"
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness and whether the model loaded |
| `GET /model` | Model metadata and its test metrics |
| `POST /predict` | Multipart image upload. Returns grade, per-grade probabilities, referable-DR probability, input-quality warnings; `explain=true` adds a Grad-CAM PNG (base64) |

### Docker

```bash
docker compose up --build               # API on :8000, dashboard on :8501
```

One CPU-only image serves both. The compose file and Dockerfile are provided; the image build itself
was not run on the development machine (Docker Desktop was not running), so treat it as untested.

### Reproduce everything

```bash
python -m src.pipeline                  # download -> prepare -> classical -> deep -> cv -> report
python -m src.pipeline --skip-existing  # resume
python -m src.data.aptos_hr             # optional: full-resolution APTOS (~9 GB download)
pytest                                  # 23 tests
```

Downloads about 450 MB from open Hugging Face mirrors (no account needed). On a 6 GB laptop GPU
(RTX 3050) the single-model runs take about 15 minutes and each 5-fold ensemble about 6 minutes of training.
Results vary slightly between runs and machines.

## How it works

```mermaid
flowchart LR
    A[IDRiD + APTOS<br/>parquet] --> B[Crop to retina<br/>resize, split]
    B --> C[Handcrafted features<br/>CLAHE, wavelet, matched filter,<br/>Gabor, top-hat, K-means]
    C --> D[SVM / KNN<br/>5-fold CV]
    B --> E[CNNs in PyTorch<br/>custom, MobileNetV2,<br/>EfficientNet-B0]
    D --> F[Evaluation<br/>QWK, AUC, bootstrap CIs]
    E --> F
    E --> CV[5-fold CV ensembles]
    CV --> F
    F --> G[Best model by<br/>cross-validated QWK]
    G --> H[FastAPI /predict]
    G --> I[Streamlit dashboard<br/>+ Grad-CAM]
```

Details: [docs/methodology.md](docs/methodology.md), [docs/dataset_notes.md](docs/dataset_notes.md).

![Preprocessing stages](assets/screenshots/preprocessing_stages.png)

## Project structure

```
├── app/api.py                  FastAPI service
├── dashboard/app.py            Streamlit dashboard
├── src/
│   ├── pipeline.py             runs every step end to end
│   ├── data/                   download, prepare, manifest loaders
│   ├── preprocessing/          filters, wavelets, handcrafted features
│   ├── models/                 SVM/KNN pipelines; CNNs and Grad-CAM
│   ├── training/               train_classical, train_deep, report
│   ├── inference/predictor.py  single-image inference used by API and dashboard
│   └── utils/                  config, metrics
├── tests/                      unit, data-integrity and API tests
├── notebooks/                  results_walkthrough.ipynb (executed); legacy/ (old, unmaintained)
├── models/best_model.pt        deployed checkpoint
├── results/                    metrics, predictions, figures, Grad-CAM examples
├── docs/                       methodology and dataset notes
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt
```

Paths can be overridden with `DR_DATA_DIR`, `DR_MODELS_DIR`, `DR_RESULTS_DIR` and `DR_MODEL_PATH`.

## Limitations

- 103 test images from one clinic and one camera. Performance elsewhere is unknown; the zero-shot rows
  above show how much a change of dataset costs.
- Fold-to-fold spread is reported for the ensembles, but repeated runs with different seeds were not done.
- Image-level grade only: no lesion segmentation, image-quality grading or macular-oedema grade.
- Grad-CAM maps are coarse (14 x 14) and sometimes highlight regions without visible lesions.

## Data and licence

- **IDRiD** - Porwal et al., *Data* 3(3), 2018, CC BY 4.0.
- **APTOS 2019 Blindness Detection** - Aravind Eye Hospital / Kaggle.

Code is MIT licensed ([LICENSE](LICENSE)). Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Contact

Harika Mallameeda, Madanapalle Institute of Technology and Science,Madanapalle.
