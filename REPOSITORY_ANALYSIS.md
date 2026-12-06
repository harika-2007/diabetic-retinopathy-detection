# Repository audit (November 2026)

What the project set out to do, what state it was in, and what was changed to make it run end to end.

## Goal

Grade diabetic retinopathy (DR) from retinal fundus photographs on the 0-4 clinical scale, comparing a
classical image-processing pipeline (wavelets, matched filters, Gabor, K-means into SVM/KNN) with deep
learning (a small CNN and MobileNetV2 transfer learning), and explain the predictions with Grad-CAM.

## Starting point

Two exploratory notebooks (`Diabetic_retinopathy_detection.ipynb`, `DR.ipynb`, kept one folder up) had
been refactored into a `src/` package, five new notebooks, docs and figures. None of the refactored code
had been executed.

### What was sound

| Item | Notes |
|---|---|
| Project idea and scope | Two datasets, two model families, interpretability. |
| Module layout | `src/{data,preprocessing,models,utils}` is a sensible split and was kept. |
| Individual filter ideas | Gaussian matched filter, Gabor bank, wavelets, Grad-CAM are all appropriate for fundus images. |
| Original notebooks | Run as written in their original environments; useful as a record of intent. |

### What was broken

| # | Problem | Evidence |
|---|---|---|
| 1 | **Nothing could run.** No dataset, no trained weights, and `requirements.txt` had OpenCV, scikit-learn, TensorFlow and PyWavelets commented out. | `data/` and `models/` held only `.gitkeep`. |
| 2 | **Package import failed.** `src/models/__init__.py` imported TensorFlow unconditionally, so even the SVM code needed it; `IDRiDLoader` never called its parent constructor and crashed on `validate_path()`. | `import src.models` raised `ModuleNotFoundError`. |
| 3 | **The headline "SVM 96.6% / KNN 94.4%" was not a real result.** The model was trained on 30 of 89 DIARETDB1 images and scored on all 89, training images included. 84 of the 89 labels were positive, so answering "DR" every time scores 84/89 = 94.4%, which is exactly the KNN figure. Labels were hard-coded by index. | Cells 28-50 of the original notebook. |
| 4 | **Deep learning was never trained.** The loop processed one batch per "epoch", was interrupted after 7 steps at about 31% test accuracy, used the test set for validation, and applied softmax before a loss configured for raw logits. | Cell 51 of `DR.ipynb`. |
| 5 | **Result figures were fabricated placeholders.** `training_curves_example.png` (98% validation accuracy), `confusion_matrix_example.png` and `dataset_samples.png` were synthetic drawings, not model or dataset output. | Files in `assets/screenshots/`. |
| 6 | **Preprocessing bugs.** `adaptive_histogram_equalization` was global `equalizeHist`; the wavelet step was a transform followed by its exact inverse (a no-op), and the refactor replaced it with an accidental 2x upsampling; `filter2D` clipped responses to 8 bits; K-means reshaped a grey image as RGB triples; the classifier received 1,728,000 raw pixels per image. | `src/preprocessing/`, `src/data/preprocessing_pipeline.py`. |
| 7 | **Notebooks unusable.** Placeholder paths (`path/to/idrid/train`), no outputs, `05_model_interpretation.ipynb` was not valid JSON, and `.gitignore` excluded every `*.ipynb`, so none were ever committed. | `notebooks/`. |
| 8 | **Repository hygiene.** A dangling submodule entry (`Diabetic-Retinopathy-Detection`, no `.gitmodules`), a Windows path in `.gitignore`, docs quoting dataset statistics that did not match the data. | `git ls-files -s`. |
| 9 | **No deployment path.** No inference code, API, app, container or tests. | - |

## What was done

1. **Data.** `src/data/download.py` fetches IDRiD (516 images, CC BY 4.0) and APTOS 2019 (3,662 images)
   from open mirrors. All 516 IDRiD labels were checked against the official ground-truth CSVs.
   `src/data/prepare.py` crops each image to the retina, resizes it and writes a manifest with fixed
   train / validation / test splits (the official IDRiD test set is kept intact).
2. **Classical pipeline.** Filters fixed; each stage summarised into 76 named features
   (`src/preprocessing/features.py`); SVM and KNN tuned with 5-fold cross-validation.
3. **Deep pipeline.** Ported to PyTorch (the machine's GPU stack; TensorFlow has no native Windows GPU
   support). Full-epoch training with GPU augmentation, class weighting, early stopping and
   checkpointing; custom CNN, MobileNetV2 and EfficientNet-B0; optional APTOS pre-training.
4. **Evaluation.** Accuracy, balanced accuracy, macro-F1, quadratic weighted kappa, referable-DR
   AUC / sensitivity / specificity, confusion matrices, bootstrap 95% confidence intervals.
   The deployed model is a 5-fold cross-validated ensemble, chosen by out-of-fold score on the
   training images only, then scored once on the test set.
5. **Deployment.** `src/inference/predictor.py`, FastAPI service (`app/api.py`), Streamlit dashboard
   (`dashboard/app.py`), Dockerfile and compose file, unit and API tests.
6. **Cleanup.** Synthetic figures replaced with generated ones, legacy notebooks moved to
   `notebooks/legacy/`, requirements pinned, docs rewritten from the actual data.

A bug introduced and caught during this work is worth recording: IDRiD names its training and test
images identically (`IDRiD_001.jpg` ...). The first version of the preparation step wrote both to one
folder, so test rows pointed at training images and every model scored at chance on "test". The
splits now live in separate folders and `tests/test_data.py` guards against a repeat.

A second bug surfaced when re-running the pipeline: the classical feature cache stored image IDs as
a Python-object array, which `numpy.load(..., allow_pickle=False)` refuses to read, so every run after
the first crashed. IDs are now saved as plain strings and an unreadable cache is rebuilt.

## Results

See the dashboard (`streamlit run dashboard/app.py`), `results/summary.json`, or the README.
