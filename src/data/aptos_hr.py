"""Optional: full-resolution APTOS 2019 for pre-training (dataset name ``aptos_hr``).

The default APTOS mirror stores images at 224 px, too coarse to show
microaneurysms. This fetches a full-resolution mirror (about 9 GB), one shard
at a time, crops each image to 512 px and deletes the shard, so it needs
under 1 GB of free disk at any moment and ends up as roughly 150 MB.

    python -m src.data.aptos_hr
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image
from sklearn.model_selection import train_test_split

from ..preprocessing.classical_filters import crop_fundus
from ..utils.config import Config
from .download import HF, download_file

REPO = "sngsfydy/aptos"
NAME = "aptos_hr"


def _shards() -> list[str]:
    r = requests.get(f"https://huggingface.co/api/datasets/{REPO}/tree/main/data", timeout=60)
    r.raise_for_status()
    return sorted(x["path"] for x in r.json() if x["path"].endswith(".parquet"))


def fetch(size: int | None = None) -> pd.DataFrame:
    size = size or Config.PROCESSED_SIZE
    out_dir = Path(Config.PROCESSED_DIR) / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(Config.RAW_DIR) / NAME
    index_path = out_dir / "index.json"
    done = json.loads(index_path.read_text()) if index_path.exists() else {}

    for shard in _shards():
        if shard in done:
            print(f"  [skip] {shard}")
            continue
        for attempt in range(4):  # large shards over a flaky link: retry a few times
            try:
                local = download_file(HF.format(repo=REPO, path=shard), raw_dir / Path(shard).name)
                break
            except (requests.RequestException, OSError) as e:
                if attempt == 3:
                    raise
                print(f"  retrying {shard} after: {e}", flush=True)
        rows, k = [], 0
        tag = Path(shard).stem.split("-")[1]
        for batch in pq.ParquetFile(local).iter_batches(batch_size=8):
            for rec in batch.to_pylist():
                im = Image.open(io.BytesIO(rec["image"]["bytes"]))
                im.draft("RGB", (2 * size, 2 * size))
                img = crop_fundus(np.asarray(im.convert("RGB")), size)
                image_id = f"{tag}_{k:04d}"
                cv2.imwrite(str(out_dir / f"{image_id}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"image_id": image_id, "grade": int(rec["label"])})
                k += 1
        done[shard] = rows
        index_path.write_text(json.dumps(done))
        local.unlink()
        print(f"  {shard}: {len(rows)} images", flush=True)

    df = pd.DataFrame([r for rows in done.values() for r in rows])
    df["dataset"] = NAME
    df["path"] = NAME + "/" + df["image_id"] + ".jpg"
    tr, va = train_test_split(df.index, test_size=0.1, stratify=df["grade"],
                              random_state=Config.TRAINING["random_state"])
    df["split"] = "train"
    df.loc[va, "split"] = "val"

    manifest_path = Path(Config.PROCESSED_DIR) / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest = pd.concat([manifest[manifest["dataset"] != NAME],
                          df[["dataset", "split", "image_id", "path", "grade"]]], ignore_index=True)
    manifest.to_csv(manifest_path, index=False)
    print(f"Added {len(df)} {NAME} images to {manifest_path}")
    print(df.groupby(["split", "grade"]).size().unstack(fill_value=0))
    return df


if __name__ == "__main__":
    fetch()
