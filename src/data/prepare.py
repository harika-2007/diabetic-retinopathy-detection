"""Turn the downloaded parquet files into cropped, resized images + a manifest.

Output::

    data/processed/<dataset>/.../<name>.jpg     fundus-cropped, square
    data/processed/manifest.csv                 dataset, split, image_id, path, grade

Splits
------
* IDRiD keeps its official test set. 20% of the official training set is held
  out (stratified, fixed seed) as a validation set for model selection.
* APTOS has no public test labels, so its training set is split 70/15/15.

Usage::

    python -m src.data.prepare
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split

from ..preprocessing.classical_filters import crop_fundus
from ..utils.config import Config

MANIFEST = Path(Config.PROCESSED_DIR) / "manifest.csv"


def _decode(raw: bytes, size: int) -> np.ndarray:
    im = Image.open(io.BytesIO(raw))
    im.draft("RGB", (2 * size, 2 * size))  # fast reduced-size JPEG decoding
    return np.asarray(im.convert("RGB"))


def _export(parquet: Path, dataset: str, label_col: str, size: int, group: str = "") -> pd.DataFrame:
    """Export one parquet file. ``group`` is a sub-folder that keeps files with
    the same name apart (IDRiD numbers its train and test images identically)."""
    rel = f"{dataset}/{group}" if group else dataset
    out_dir = Path(Config.PROCESSED_DIR) / rel
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(batch_size=16):
        for rec in batch.to_pylist():
            stem = Path(rec["image"]["path"]).stem
            image_id = f"{group}/{stem}" if group else stem
            dest = out_dir / f"{stem}.jpg"
            if not dest.exists():
                img = crop_fundus(_decode(rec["image"]["bytes"], size), size)
                cv2.imwrite(str(dest), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"dataset": dataset, "image_id": image_id,
                         "path": f"{rel}/{stem}.jpg", "grade": int(rec[label_col])})
    return pd.DataFrame(rows)


def prepare(size: int | None = None) -> pd.DataFrame:
    size = size or Config.PROCESSED_SIZE
    seed = Config.TRAINING["random_state"]
    raw = Path(Config.RAW_DIR)
    frames = []

    idrid = raw / "idrid"
    if idrid.exists():
        print("Preparing IDRiD ...")
        train = _export(next(idrid.glob("train-*.parquet")), "idrid", "label", size, "train")
        test = _export(next(idrid.glob("test-*.parquet")), "idrid", "label", size, "test")
        tr_idx, va_idx = train_test_split(train.index, test_size=Config.TRAINING["val_size"],
                                          stratify=train["grade"], random_state=seed)
        train["split"] = "train"
        train.loc[va_idx, "split"] = "val"
        test["split"] = "test"
        frames += [train, test]

    aptos = raw / "aptos"
    if aptos.exists():
        print("Preparing APTOS ...")
        # The mirror ships APTOS at 224 px; keep that instead of upsampling.
        df = _export(next(aptos.glob("*.parquet")), "aptos", "label_code", min(size, 224))
        tr_idx, rest = train_test_split(df.index, test_size=0.30, stratify=df["grade"],
                                        random_state=seed)
        va_idx, te_idx = train_test_split(rest, test_size=0.5, stratify=df.loc[rest, "grade"],
                                          random_state=seed)
        df["split"] = "train"
        df.loc[va_idx, "split"] = "val"
        df.loc[te_idx, "split"] = "test"
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No raw data in {raw}. Run `python -m src.data.download` first.")
    manifest = pd.concat(frames, ignore_index=True)[["dataset", "split", "image_id", "path", "grade"]]
    if manifest["path"].duplicated().any():
        raise RuntimeError("Two manifest rows point at the same image file.")
    manifest.to_csv(MANIFEST, index=False)
    print(manifest.groupby(["dataset", "split", "grade"]).size().unstack(fill_value=0))
    print(f"Wrote {MANIFEST} ({len(manifest)} images)")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=None)
    prepare(ap.parse_args().size)
