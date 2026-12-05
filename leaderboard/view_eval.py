"""Evaluate cached predictions on the normal and mixed holdout views.

These are report-only views of the frozen test split. The confidence threshold
is the frozen one from each model's main result; nothing is tuned here.

Usage:
  python leaderboard/view_eval.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import evaluate  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"
COCO3 = ["apple", "banana", "orange"]
ALL = ["apple", "banana", "orange", "pear"]
VIEWS = {
    "normal": "leaderboard_normal.csv",
    "mixed": "leaderboard_mixed.csv",
}


def main():
    for view, out_name in VIEWS.items():
        gt = json.load(open(DATA / "annotations" / f"{view}.json"))
        rows = []
        for path in sorted(RESULTS.glob("*.json")):
            data = json.load(open(path))
            if "row" not in data:
                continue
            row = data["row"]
            if not row.get("commercial", True):
                continue
            pred_path = RESULTS / "preds" / f"{row['model']}_test.json"
            if not pred_path.exists():
                continue
            preds = json.load(open(pred_path))
            conf = row["conf"]
            common = evaluate(gt, preds, COCO3, conf)
            full = evaluate(gt, preds, ALL, conf)
            pear = full["per_class"].get("pear", {})
            rows.append(dict(
                model=row["model"], kind=row.get("kind"), conf=conf,
                images=len(gt["images"]), boxes=len(gt["annotations"]),
                mAP50_3=common["mAP50"], mAP50_95_3=common["mAP50_95"],
                precision_3=common["precision"], recall_3=common["recall"],
                macro_f1_3=common["macro_f1"], mae_3=common["mae"],
                mAP50_4=full["mAP50"], mAP50_95_4=full["mAP50_95"],
                macro_f1_4=full["macro_f1"], mae_4=full["mae"],
                pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
                pear_f1=pear.get("f1")))
        if not rows:
            print(f"no cached commercial predictions for {view}")
            continue
        df = pd.DataFrame(rows).sort_values(["mAP50_4", "mAP50_3"], ascending=False)
        df.round(3).to_csv(RESULTS / out_name, index=False)
        print(f"\n[{view}] {len(gt['images'])} images / {len(gt['annotations'])} boxes")
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
