"""Small synthetic checks for the metric code; no model or dataset needed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.ensembles import nms  # noqa: E402
from leaderboard.evaluate import (  # noqa: E402
    empty_metrics, eval_prf, iou, roc_auc, xywh_to_xyxy,
)


def box(x, y, w=10, h=10):
    return [x, y, w, h]


def test_iou_and_conversion():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 10, 10]) == 0.0
    assert xywh_to_xyxy([2, 3, 4, 5]) == [2, 3, 6, 8]


def test_perfect_predictions():
    gt = dict(
        images=[dict(id=1), dict(id=2)],
        categories=[dict(id=0, name="apple"), dict(id=1, name="banana")],
        annotations=[
            dict(image_id=1, category_id=0, bbox=box(0, 0)),
            dict(image_id=2, category_id=1, bbox=box(5, 5)),
        ],
    )
    preds = [
        dict(image_id=1, category_id=0, bbox=box(0, 0), score=0.9),
        dict(image_id=2, category_id=1, bbox=box(5, 5), score=0.8),
    ]
    m = eval_prf(gt, preds, ["apple", "banana"], conf=0.5)
    assert m["macro_f1"] == 1.0
    assert m["mean_iou"] == 1.0
    assert m["mean_iou_gt"] == 1.0
    assert m["mae"] == 0.0


def test_confusion_is_a_false_positive():
    gt = dict(
        images=[dict(id=1)],
        categories=[dict(id=0, name="apple"), dict(id=1, name="banana")],
        annotations=[dict(image_id=1, category_id=0, bbox=box(0, 0))],
    )
    preds = [dict(image_id=1, category_id=1, bbox=box(0, 0), score=0.9)]
    m = eval_prf(gt, preds, ["apple", "banana"], conf=0.5)
    assert m["per_class"]["apple"]["fn"] == 1
    assert m["per_class"]["banana"]["fp"] == 1
    assert m["macro_f1"] == 0.0


def test_mae_is_per_class_then_averaged():
    gt = dict(
        images=[dict(id=1)],
        categories=[dict(id=0, name="apple"), dict(id=1, name="banana")],
        annotations=[dict(image_id=1, category_id=0, bbox=box(0, 0)),
                     dict(image_id=1, category_id=0, bbox=box(30, 30))],
    )
    preds = [dict(image_id=1, category_id=1, bbox=box(0, 0), score=0.9),
             dict(image_id=1, category_id=1, bbox=box(30, 30), score=0.9),
             dict(image_id=1, category_id=1, bbox=box(60, 60), score=0.9)]
    m = eval_prf(gt, preds, ["apple", "banana"], conf=0.5)
    # apple |0-2|=2, banana |3-0|=3 -> mean 2.5, not the total count error of 1
    assert m["per_class"]["apple"]["mae"] == 2.0
    assert m["per_class"]["banana"]["mae"] == 3.0
    assert m["mae"] == 2.5


def test_roc_auc_ranks_presence():
    gt = dict(
        images=[dict(id=1), dict(id=2)],
        categories=[dict(id=0, name="apple")],
        annotations=[dict(image_id=1, category_id=0, bbox=box(0, 0))],
    )
    good = [dict(image_id=1, category_id=0, bbox=box(0, 0), score=0.9),
            dict(image_id=2, category_id=0, bbox=box(0, 0), score=0.1)]
    bad = [dict(image_id=1, category_id=0, bbox=box(0, 0), score=0.1),
           dict(image_id=2, category_id=0, bbox=box(0, 0), score=0.9)]
    assert roc_auc(gt, good, ["apple"]) == 1.0
    assert roc_auc(gt, bad, ["apple"]) == 0.0


def test_empty_metrics():
    gt = dict(images=[dict(id=1), dict(id=2)],
              categories=[dict(id=0, name="apple")], annotations=[])
    preds = [dict(image_id=1, category_id=0, bbox=box(0, 0), score=0.9)]
    m = empty_metrics(gt, preds, ["apple"], conf=0.5)
    assert m["empty_images"] == 2
    assert m["empty_fp_total"] == 1
    assert m["empty_fp_per_image"] == 0.5
    assert m["empty_fp_rate"] == 0.5
    assert m["empty_fp_by_class"]["apple"] == 1


def test_nms_keeps_best_of_overlapping_same_class():
    preds = [
        dict(image_id=1, category_id=0, bbox=box(0, 0), score=0.9),
        dict(image_id=1, category_id=0, bbox=box(1, 1), score=0.8),
        dict(image_id=1, category_id=0, bbox=box(50, 50), score=0.7),
    ]
    kept = nms(preds, thr=0.5)
    assert len(kept) == 2
    assert kept[0]["score"] == 0.9
