"""Recompute stored metrics from cached predictions after an evaluator change.

`leaderboard/run.py` stores the overall, hard and empty blocks in each model JSON.
When metric code changes, the raw predictions are still valid, so this script
re-evaluates them without loading a detector.

Usage:
  python leaderboard/reevaluate.py
  python leaderboard/ensembles.py      # ensembles have no cached prediction file
  python leaderboard/slices.py
  python leaderboard/occluded_eval.py
  python leaderboard/view_eval.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import empty_metrics, evaluate  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"
COCO3 = ["apple", "banana", "orange"]
ALL = ["apple", "banana", "orange", "pear"]


def row_from_blocks(model, kind, conf, common, full, hard3, hard4, empty):
    pear = full["per_class"].get("pear", {})
    return dict(
        model=model, kind=kind, conf=conf,
        mAP50_3=common["mAP50"], mAP50_95_3=common["mAP50_95"],
        mAP75_3=common.get("mAP75"), mAP90_3=common.get("mAP90"),
        precision_3=common["precision"], recall_3=common["recall"],
        macro_f1_3=common["macro_f1"], mean_iou_3=common.get("mean_iou"),
        mean_iou_gt_3=common.get("mean_iou_gt"), mae_3=common["mae"],
        roc_auc_3=common.get("roc_auc"),
        mAP50_4=full["mAP50"], mAP50_95_4=full["mAP50_95"],
        mAP75_4=full.get("mAP75"), mAP90_4=full.get("mAP90"),
        precision_4=full["precision"], recall_4=full["recall"],
        macro_f1_4=full["macro_f1"], mean_iou_4=full.get("mean_iou"),
        mean_iou_gt_4=full.get("mean_iou_gt"), mae_4=full["mae"],
        roc_auc_4=full.get("roc_auc"),
        mAP50_hard=hard3.get("mAP50"), mAP50_95_hard=hard3.get("mAP50_95"),
        macro_f1_hard=hard3.get("macro_f1"), mean_iou_hard=hard3.get("mean_iou"),
        mean_iou_gt_hard=hard3.get("mean_iou_gt"), mae_hard=hard3.get("mae"),
        mAP50_hard_4=hard4.get("mAP50"), macro_f1_hard_4=hard4.get("macro_f1"),
        empty_fp_per_image=empty.get("empty_fp_per_image"),
        empty_fp_rate=empty.get("empty_fp_rate"),
        empty_images=empty.get("empty_images"),
        empty_fp_total=empty.get("empty_fp_total"),
        pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
        pear_f1=pear.get("f1"), pear_mean_iou=pear.get("mean_iou"),
    )


def main():
    test = json.load(open(DATA / "annotations" / "test.json"))
    hard = json.load(open(DATA / "annotations" / "hard.json"))
    empty_gt = json.load(open(DATA / "annotations" / "empty.json"))
    updated = 0
    for path in sorted(RESULTS.glob("*.json")):
        data = json.load(open(path))
        if "row" not in data:
            continue
        row = data["row"]
        model = row.get("model")
        pred_path = RESULTS / "preds" / f"{model}_test.json"
        if not pred_path.exists():
            continue
        preds = json.load(open(pred_path))
        conf = row["conf"]
        common = evaluate(test, preds, COCO3, conf)
        full = evaluate(test, preds, ALL, conf)
        hard3 = evaluate(hard, preds, COCO3, conf)
        hard4 = evaluate(hard, preds, ALL, conf)
        empty = empty_metrics(empty_gt, preds, ALL, conf)
        new_row = row_from_blocks(model, row.get("kind"), conf,
                                  common, full, hard3, hard4, empty)
        for key in ("open_vocab", "commercial", "latency_ms"):
            if key in row:
                new_row[key] = row[key]
        data.update(row=new_row, per_class=full["per_class"],
                    ap=full["per_class_ap"], common=common, full=full,
                    hard3=hard3, hard4=hard4, empty=empty)
        json.dump(data, open(path, "w"), indent=1)
        updated += 1
        print(f"{model}: hard F1_3 {hard3['macro_f1']:.3f}, "
              f"hard F1_4 {hard4['macro_f1']:.3f}")

    lb_path = RESULTS / "leaderboard.csv"
    if lb_path.exists():
        lb = pd.read_csv(lb_path)
        for i, row in lb.iterrows():
            path = RESULTS / f"{row['model']}.json"
            if not path.exists():
                continue
            new = json.load(open(path)).get("row")
            if not new:
                continue
            for key, value in new.items():
                if key in lb.columns:
                    lb.at[i, key] = value
        lb.to_csv(lb_path, index=False)
    print(f"updated {updated} model files")


if __name__ == "__main__":
    main()
