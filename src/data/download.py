"""Download the public datasets used by this project.

All sources are open mirrors on the Hugging Face Hub and need no account:

* ``idrid``     - IDRiD "B. Disease Grading" (516 images, official 413/103
                  train/test split, CC BY 4.0). Primary benchmark.
* ``aptos``     - APTOS 2019 training set (3,662 images, pre-resized to
                  224x224). Optional extra pre-training data.
* ``diaretdb1`` - DIARETDB1 (89 images). Optional, used only by the legacy
                  classical notebook.

Usage::

    python -m src.data.download                # idrid only
    python -m src.data.download --datasets idrid aptos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

from ..utils.config import Config

HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

SOURCES = {
    "idrid": {
        "repo": "amin-nejad/idrid-disease-grading",
        "files": [
            "data/train-00000-of-00001-d81b05cdbfbe95cd.parquet",
            "data/test-00000-of-00001-3eaaa0286c6f240e.parquet",
        ],
    },
    "aptos": {
        "repo": "bumbledeep/aptos",
        "files": ["data/train-00000-of-00001.parquet"],
    },
    "diaretdb1": {
        "repo": "MahsaTorki/DIARETDB1_Database",
        "files": ["DIARETDB1.zip"],
    },
}


def download_file(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    """Stream ``url`` to ``dest``; skip if a complete copy already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        if dest.exists() and total and dest.stat().st_size == total:
            print(f"  [skip] {dest.name} already downloaded")
            return dest
        tmp = dest.with_suffix(dest.suffix + ".part")
        done = 0
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
                done += len(block)
                if total:
                    pct = 100 * done / total
                    sys.stdout.write(f"\r  {dest.name}: {pct:5.1f}% of {total / 1e6:.0f} MB")
                    sys.stdout.flush()
        print()
        if total and done != total:
            raise IOError(f"Incomplete download for {url}: {done} of {total} bytes")
        tmp.replace(dest)
    return dest


def download(datasets: list[str]) -> None:
    raw = Path(Config.RAW_DIR)
    for name in datasets:
        src = SOURCES[name]
        print(f"Downloading {name} from {src['repo']}")
        for path in src["files"]:
            download_file(HF.format(repo=src["repo"], path=path), raw / name / Path(path).name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["idrid"], choices=sorted(SOURCES))
    download(p.parse_args().datasets)


if __name__ == "__main__":
    main()
