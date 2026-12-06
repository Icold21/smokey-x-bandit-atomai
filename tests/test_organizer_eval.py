"""The organiser evaluator must score original photos, not augmented copies."""
import json
from pathlib import Path

from leaderboard.eval_organizer import count_metrics, load_subset


def test_load_subset_skips_augmented_copies(tmp_path):
    payload = dict(
        images=[
            dict(id=1, file_name="images/apple_001.jpg", width=640, height=640),
            dict(id=2, file_name="images/aug_noise_apple_001.jpg", width=640, height=640),
        ],
        annotations=[
            dict(id=1, image_id=1, category_id=1, bbox=[0, 0, 10, 10], area=100, iscrowd=0),
            dict(id=2, image_id=2, category_id=1, bbox=[0, 0, 10, 10], area=100, iscrowd=0),
        ],
        categories=[dict(id=1, name="apple", supercategory="fruit")],
    )
    (tmp_path / "annotations.json").write_text(json.dumps(payload), encoding="utf-8")
    subset = load_subset(tmp_path)
    assert [im["id"] for im in subset["images"]] == [1]
    assert [a["id"] for a in subset["annotations"]] == [1]


def test_count_metrics_uses_per_class_average():
    gt = dict(
        images=[dict(id=1, width=10, height=10), dict(id=2, width=10, height=10)],
        annotations=[
            dict(id=1, image_id=1, category_id=1, bbox=[0, 0, 1, 1], area=1, iscrowd=0),
            dict(id=2, image_id=2, category_id=1, bbox=[0, 0, 1, 1], area=1, iscrowd=0),
            dict(id=3, image_id=1, category_id=2, bbox=[0, 0, 1, 1], area=1, iscrowd=0),
        ],
        categories=[dict(id=1, name="apple"), dict(id=2, name="pear")],
    )
    preds = [
        dict(image_id=1, category_id=1, bbox=[0, 0, 1, 1], score=0.9),
        dict(image_id=2, category_id=1, bbox=[0, 0, 1, 1], score=0.9),
        dict(image_id=1, category_id=1, bbox=[5, 5, 6, 6], score=0.8),
        dict(image_id=1, category_id=2, bbox=[0, 0, 1, 1], score=0.9),
    ]
    out = count_metrics(gt, preds, conf=0.5)
    # apple: image 1 predicts 2 vs 1 GT, image 2 predicts 1 vs 1 -> 0.5
    # pear:  image 1 predicts 1 vs 1, image 2 predicts 0 vs 0 -> 0.0
    assert out["per_class"] == {"apple": 0.5, "pear": 0.0}
    assert out["macro"] == 0.25
    assert out["total"] == 0.5
    assert out["exact_image_accuracy"] == 0.5
