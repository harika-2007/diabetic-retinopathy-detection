from pathlib import Path

import pandas as pd
import pytest

from src.utils.config import Config

MANIFEST = Path(Config.PROCESSED_DIR) / "manifest.csv"
pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="datasets not prepared")


def test_every_row_has_its_own_file():
    """IDRiD numbers its train and test images identically (IDRiD_001.jpg ...).
    Guard against the two splits ever sharing a file."""
    df = pd.read_csv(MANIFEST)
    assert not df["path"].duplicated().any()
    assert not df[["dataset", "image_id"]].duplicated().any()
    sample = df["path"].sample(50, random_state=0)
    assert all((Path(Config.PROCESSED_DIR) / p).exists() for p in sample)


def test_idrid_official_split():
    df = pd.read_csv(MANIFEST)
    idrid = df[df["dataset"] == "idrid"]
    test = idrid[idrid["split"] == "test"]
    assert len(test) == 103
    assert idrid["split"].isin(["train", "val"]).sum() == 413
    assert test["grade"].value_counts().sort_index().tolist() == [34, 5, 32, 19, 13]
    assert test["path"].str.startswith("idrid/test/").all()
