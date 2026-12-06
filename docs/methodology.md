# Methodology

Task: given a retinal fundus photograph, predict the DR severity grade (0 No DR, 1 Mild, 2 Moderate,
3 Severe, 4 Proliferative). A binary "referable DR" score (grade 2 or worse) is derived from the same
model by summing the probabilities of grades 2-4.

## Evaluation protocol

- **Benchmark:** IDRiD official test set, 103 images, touched only for the final evaluation.
- **Model selection:** single-model runs hold out 83 images from the official training set (stratified,
  seed 42) and keep the checkpoint with the best validation quadratic weighted kappa. Cross-validated
  ensembles (below) are compared by out-of-fold QWK on all 413 training images, and the deployed model
  is the ensemble with the best out-of-fold QWK. The test set plays no part in either choice.
- **Metrics:** accuracy, balanced accuracy, macro-F1, quadratic weighted kappa (QWK), share of
  predictions within one grade, and for referable DR the ROC AUC, sensitivity and specificity at a
  0.5 threshold.
- **Uncertainty:** 1,000-sample percentile bootstrap, 95% intervals. With 103 test images the
  interval on accuracy is roughly +/- 9 points.
- **Baseline:** always predicting the most common grade scores 33% accuracy and QWK 0.

## Classical pipeline

`src/preprocessing/` and `src/training/train_classical.py`.

| Stage | What it does | Features kept |
|---|---|---|
| Fundus crop | Remove the camera border, scale the retina to 512 px | mean / std of R, G, B |
| Green channel + CLAHE | Best lesion contrast; local equalisation corrects uneven lighting | 12-bin histogram |
| Haar wavelet | Soft-threshold denoising (VisuShrink); 3-level decomposition | energy and std of 9 detail bands |
| Gaussian matched filter | Zero-mean Gaussian line profile at 12 orientations traces vessels | mean, std, 95th percentile, vessel density |
| Gabor bank | 8 orientations at wavelengths 6, 12, 24 px | mean, std, 99th percentile per wavelength |
| Top-hat / black-hat | Small bright blobs (exudates) and dark blobs (haemorrhages, microaneurysms) | blob area, count and largest blob at two thresholds |
| K-means, k = 3 | Dark / mid / bright intensity clusters | cluster centres and fractions |

That gives 76 numbers per image. They are standardised and classified with:

- **SVM**, RBF kernel, balanced class weights; C and gamma tuned
- **KNN**; k and distance weighting tuned

Tuning uses 5-fold stratified cross-validation on the 413 development images with the scaler inside the
pipeline, scored by QWK. The chosen model is refitted on all 413 and evaluated once on the test set.

## Deep learning pipeline

`src/models/deep_models.py` and `src/training/train_deep.py` (PyTorch).

| Model | Parameters | Start |
|---|---|---|
| Custom CNN - the original notebook's 3 strided convolutions + 3 dense layers, with batch-norm and dropout added | 1.7 M | random |
| MobileNetV2 | 2.2 M | ImageNet |
| EfficientNet-B0 | 4.0 M | ImageNet |

Each backbone ends in global average pooling, dropout 0.3 and a 5-way linear layer that outputs logits.

Training settings:

- Input 448 x 448 (224 for APTOS-only runs); batch 16; up to 30 epochs
- AdamW, one-cycle learning-rate schedule (peak 3e-4), weight decay 1e-4, mixed precision
- Cross-entropy with label smoothing 0.1 and square-root inverse-frequency class weights
- GPU augmentation: rotation +/- 25 degrees, zoom up to 1.25x, shift, horizontal and vertical flips,
  brightness / contrast / saturation jitter
- Checkpoint with the best validation QWK is kept; training stops after 12 epochs without improvement
- Test-time augmentation: average of the image and its horizontal flip

**APTOS pre-training.** A second set of runs trains on APTOS (2,563 images, 224 px), reports the
zero-shot score on IDRiD, then fine-tunes that checkpoint on IDRiD at 448 px. An optional run
(`python -m src.data.aptos_hr`) does the same with full-resolution APTOS images (3,662 images,
cropped to 512 px, 90/10 train/validation split) at 448 px for 12 epochs; the deployed ensemble starts
from that checkpoint.

**5-fold cross-validated ensembles** (`src/training/train_cv.py`). The 413 training images are split
into 5 stratified folds. For each fold a model is trained on the other four for a fixed 15 epochs
(peak learning rate 2e-4) and its final weights are kept, so nothing is selected by looking at the
held-out fold. Each training image is then predicted by the one model that never saw it; metrics on
these out-of-fold predictions are an unbiased estimate over 413 images, five times the size of the
single validation split. The deployed predictor averages the softmax outputs of all five models
(each with flip test-time augmentation) and averages their Grad-CAM maps.

## Interpretation

Grad-CAM (Selvaraju et al., 2017) on the last convolutional feature map, for the predicted class.
At 448 px input the map is 14 x 14, so it localises regions rather than individual lesions.

## Limitations

- 103 test images; conclusions about small differences between models are not supported.
- Single-model runs select checkpoints on 83 images, which is noisy; the cross-validated ensembles
  avoid this, but the choice between ensemble configurations is still made on 413 images.
- Fold-to-fold spread is reported for the ensembles; repeated runs with different seeds were not done.
- Out-of-fold scores run higher than test scores for every model (deployed model: QWK 0.88 vs 0.80), which
  suggests the official test images are somewhat harder than the training images.
- Single-centre data; no external validation on another camera or population.
- Image-level grades only: no lesion segmentation, image-quality assessment or macular oedema grade.
