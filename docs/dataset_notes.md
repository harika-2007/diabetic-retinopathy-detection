# Datasets

Counts below are read from `data/processed/manifest.csv`, not quoted from papers.

## IDRiD - primary benchmark

Indian Diabetic Retinopathy Image Dataset, sub-challenge B "Disease Grading" (Porwal et al., 2018).

- 516 colour fundus photographs, 4288 x 2848 px, 50 degree field of view, one clinic in India
- Graded 0-4 by ophthalmologists (international clinical DR severity scale)
- Licence: CC BY 4.0
- Source used: `amin-nejad/idrid-disease-grading` on the Hugging Face Hub. All 516 labels were compared
  with the official ground-truth CSVs from the original archive: 0 mismatches.

| Split | No DR | Mild | Moderate | Severe | Proliferative | Total |
|---|---|---|---|---|---|---|
| Train | 107 | 16 | 109 | 59 | 39 | 330 |
| Validation (held out from official train) | 27 | 4 | 27 | 15 | 10 | 83 |
| Test (official) | 34 | 5 | 32 | 19 | 13 | 103 |

The official training and test images share file names (`IDRiD_001.jpg` ...), so the two sets are kept
in separate folders (`idrid/train`, `idrid/test`).

## APTOS 2019 - auxiliary pre-training data

Kaggle "APTOS 2019 Blindness Detection" training set (Aravind Eye Hospital, India).

- 3,662 images with public labels; the competition's test labels were never released
- Source used: `bumbledeep/aptos` on the Hugging Face Hub, which stores the images already resized to
  224 x 224 px. That is too coarse to resolve microaneurysms, so APTOS is used only to pre-train.
- Split here 70 / 15 / 15 (stratified, seed 42): 2,563 train, 549 validation, 550 test
- **Full resolution (optional, dataset name `aptos_hr`):** `python -m src.data.aptos_hr` streams the
  same 3,662 images at original resolution from `sngsfydy/aptos` (13 parquet shards, about 9 GB),
  crops each to the retina at 512 px and deletes the shard, so it needs under 1 GB of free disk at a
  time. Split 90 / 10 (3,295 train, 367 validation; no test split, since it is used only for
  pre-training). Grade counts match the table below. The deployed model is pre-trained on this set.

| Grade | No DR | Mild | Moderate | Severe | Proliferative |
|---|---|---|---|---|---|
| Images | 1,805 | 370 | 999 | 193 | 295 |

## DIARETDB1 - not used for training

The original classical notebook used DIARETDB1 (89 images). 84 of the 89 show DR, leaving 5 negatives:
too few to train or evaluate a DR / no-DR classifier. It has no severity grades. `src/data/download.py`
can still fetch it (`--datasets diaretdb1`) for anyone who wants the lesion annotations.

## Preparation

`python -m src.data.prepare` does the following for every image:

1. Find the illuminated retina by thresholding and keeping the largest connected region.
2. Crop to its bounding box and pad to a square, so the retina has the same scale in every image.
3. Resize to 512 x 512 (IDRiD) and save as JPEG, quality 95.

## Caveats

- **Class imbalance.** Only 25 IDRiD images are Mild (5 in the test set). Per-grade numbers for that
  class are very noisy.
- **Single source.** Both datasets come from Indian clinics; IDRiD from one camera model. Results do not
  establish performance elsewhere.
- **Label noise.** DR grading is subjective between neighbouring grades; APTOS in particular is known to
  have noisier labels than IDRiD.
- **Not for clinical use.** The datasets are anonymised research data and the models trained on them
  are research prototypes.

## References

- Porwal P. et al. "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic
  Retinopathy Screening Research." *Data* 3(3), 2018. DOI 10.3390/data3030025
- Karthik, Maggie, Dane. "APTOS 2019 Blindness Detection." Kaggle, 2019.
- Kauppi T. et al. "DIARETDB1 diabetic retinopathy database and evaluation protocol." BMVC 2007.
