"""Check the 200-photo submission set against the organiser requirements."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "submission" / "manifest.csv"


@pytest.mark.skipif(not MANIFEST.exists(), reason="submission set not built")
def test_submission_quotas_and_split():
    m = pd.read_csv(MANIFEST)
    assert len(m) == 200
    train, val = m[m.split == "train"], m[m.split == "val"]
    assert len(train) == 150 and len(val) == 50
    assert (train.boxes == 0).sum() == 30
    assert (val.boxes == 0).sum() == 10
    # At least 160 frames with objects and 40 empty overall.
    assert (m.boxes > 0).sum() == 160
    assert (m.boxes == 0).sum() == 40
    for part, minimum in ((train, 40), (val, 15)):
        for c in ("apple", "banana", "orange", "pear"):
            assert part[c].sum() >= minimum, (part.split.iloc[0], c)
    # At least 60 instances of each class across the whole set.
    for c in ("apple", "banana", "orange", "pear"):
        assert m[c].sum() >= 60, c


@pytest.mark.skipif(not MANIFEST.exists(), reason="submission set not built")
def test_submission_groups_do_not_leak():
    m = pd.read_csv(MANIFEST)
    m["key"] = m.source + "/" + m.group.astype(str)
    train = set(m[m.split == "train"].key)
    val = set(m[m.split == "val"].key)
    assert not train & val


@pytest.mark.skipif(not MANIFEST.exists(), reason="submission set not built")
def test_submission_sources_are_attributed_public_photos():
    m = pd.read_csv(MANIFEST)
    assert m.licence.notna().all() and (m.licence != "").all()
    # No image may be presented as team-owned in the public set.
    assert "own" not in set(m.source)
