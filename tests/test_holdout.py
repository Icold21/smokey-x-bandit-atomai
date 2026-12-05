"""The holdout must stay disjoint from every training/tuning pool."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "fruitbench" / "annotations"


def load(split):
    return json.load(open(ANN / f"{split}.json"))


def test_test_split_does_not_appear_in_training_splits():
    test = load("test")
    test_names = {im["file_name"] for im in test["images"]}
    test_groups = {(im.get("source", ""), im.get("group")) for im in test["images"]}
    for split in ("train", "val", "dev"):
        gt = load(split)
        assert not test_names & {im["file_name"] for im in gt["images"]}, split
        assert not test_groups & {(im.get("source", ""), im.get("group"))
                                  for im in gt["images"]}, split


def test_hard_empty_normal_mixed_are_holdout_sub_views():
    test_ids = {im["id"] for im in load("test")["images"]}
    for name in ("hard", "empty", "normal", "mixed"):
        view = load(name)
        assert {im["id"] for im in view["images"]} <= test_ids, name


def test_val_tune_is_a_val_sub_view():
    val_ids = {im["id"] for im in load("val")["images"]}
    assert {im["id"] for im in load("val_tune")["images"]} <= val_ids


def test_holdout_audit_has_no_near_duplicates():
    path = ANN / "holdout_audit.json"
    if not path.exists():
        pytest.skip("holdout audit not generated")
    audit = json.load(open(path))
    assert all(v == 0 for v in audit["file_name_overlap"].values())
    assert all(v == 0 for v in audit["group_overlap"].values())
    if "hash" in audit:
        assert audit["hash"]["at_most_8"] == 0


def test_yolo_export_has_no_holdout():
    yaml_path = ROOT / "data" / "fruitbench" / "yolo" / "data.yaml"
    if not yaml_path.exists():
        pytest.skip("YOLO export not generated")
    text = yaml_path.read_text(encoding="utf-8")
    assert "test:" not in text
    assert not (yaml_path.parent / "images" / "test").exists()
    assert not (yaml_path.parent / "labels" / "test").exists()


def test_submission_set_does_not_touch_holdout():
    manifest = ROOT / "data" / "submission" / "manifest.csv"
    if not manifest.exists():
        pytest.skip("submission set not built")
    import pandas as pd

    m = pd.read_csv(manifest)
    test_names = {Path(im["file_name"]).name for im in load("test")["images"]}
    assert not set(m.file) & test_names
