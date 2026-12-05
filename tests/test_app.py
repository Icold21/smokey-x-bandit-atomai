"""Tests for the product pipeline, SQLite history and UI shell."""
import csv
import json
import os
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.db import HistoryDB  # noqa: E402
from app.llm import build_prompt, parse_json  # noqa: E402
from app.pipeline import Detection, FruitPipeline, nms, summarize_counts, write_batch_csv  # noqa: E402


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def predict(self, path, conf=0.01):
        return self.boxes


def make_image(path, size=(120, 90)):
    Image.new("RGB", size, "white").save(path)
    return path


def test_nms_removes_same_class_duplicate():
    a = Detection("apple", 0.9, [0, 0, 10, 10])
    b = Detection("apple", 0.8, [1, 1, 11, 11])
    c = Detection("pear", 0.7, [1, 1, 11, 11])
    kept = nms([a, b, c])
    assert len(kept) == 2
    assert {d.label for d in kept} == {"apple", "pear"}


def test_pipeline_counts_and_threshold(tmp_path):
    img = make_image(tmp_path / "scene.jpg")
    fake = FakeDetector([
        {"box": [1, 1, 30, 30], "score": 0.9, "label": "apple"},
        {"box": [40, 10, 80, 50], "score": 0.8, "label": "pear"},
        {"box": [90, 60, 110, 85], "score": 0.2, "label": "apple"},
    ])
    p = FruitPipeline(detector=fake, pearfix=False, conf=0.5, pear_threshold=0.5)
    r = p.detect(img)
    assert r.counts == {"apple": 1, "banana": 0, "orange": 0, "pear": 1}
    assert not r.empty
    assert len(r.detections) == 2


def test_pipeline_empty_and_error(tmp_path):
    img = make_image(tmp_path / "empty.jpg")
    p = FruitPipeline(detector=FakeDetector([]), pearfix=False, conf=0.5)
    assert p.detect(img).empty
    bad = p.detect(tmp_path / "missing.jpg")
    assert bad.error and bad.empty


def test_batch_csv(tmp_path):
    img = make_image(tmp_path / "one.jpg")
    fake = FakeDetector([{"box": [1, 1, 20, 20], "score": 0.9, "label": "banana"}])
    p = FruitPipeline(detector=fake, pearfix=False, conf=0.5)
    results = p.detect_many([img])
    det, summary = write_batch_csv(results, tmp_path / "out")
    assert det.exists() and summary.exists()
    rows = list(csv.reader(open(summary, encoding="utf-8-sig"), delimiter=";"))
    assert rows[0][0] == "image" and rows[1][1:] == ["0", "1", "0", "0", "0", ""]
    stats = summarize_counts(results)
    assert stats["images"] == 1 and stats["fruits"]["banana"] == 1


def test_history_roundtrip(tmp_path):
    db = HistoryDB(tmp_path / "history.sqlite")
    scene_id = db.add_scene(tmp_path / "a.jpg", "rfdetr-s", 0.43, 0.7,
                            {"apple": 2, "banana": 0, "orange": 0, "pear": 1},
                            [{"label": "apple", "score": 0.9,
                              "box": [0, 0, 10, 10]}], b"thumb", "test")
    scene = db.get_scene(scene_id)
    assert scene["counts"]["apple"] == 2 and scene["note"] == "test"
    csv_path = db.export(tmp_path / "out.csv", "csv")
    json_path = db.export(tmp_path / "out.json", "json")
    assert csv_path.exists() and json_path.exists()
    assert json.load(open(json_path))[0]["model"] == "rfdetr-s"
    db.delete_scene(scene_id)
    assert db.get_scene(scene_id) is None


def test_card_prompt_and_json_parse():
    prompt = build_prompt({"apple": 2, "pear": 1})
    assert "apple x2" in prompt and "pear x1" in prompt
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_ui_shell_starts_without_model(tmp_path):
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    from app.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(db_path=tmp_path / "ui.sqlite")
    assert win.tabs.count() == 3
    assert win.windowTitle()
    win.close()
    app.processEvents()
