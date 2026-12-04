"""Evaluate cached predictions on the fixed occluded holdout view.

Report-only: the confidence threshold is the frozen one from the main result, and
nothing is tuned here.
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


def main():
    gt = json.load(open(DATA / "annotations" / "occluded.json"))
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
            mAP50_3=common["mAP50"], mAP50_95_3=common["mAP50_95"],
            precision_3=common["precision"], recall_3=common["recall"],
            macro_f1_3=common["macro_f1"], mAP50_4=full["mAP50"],
            macro_f1_4=full["macro_f1"], pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
            pear_f1=pear.get("f1"), images=len(gt["images"]),
            boxes=len(gt["annotations"])))
    if not rows:
        print("no cached commercial predictions")
        return
    df = pd.DataFrame(rows).sort_values("mAP50_3", ascending=False)
    df.round(3).to_csv(RESULTS / "leaderboard_occluded.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
