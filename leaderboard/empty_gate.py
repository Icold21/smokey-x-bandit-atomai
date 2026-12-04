"""Measure the empty-scene veto: trade fruit-scene recall for fewer false positives.

A veto says "if the maximum score is below tau, show nothing". This script sweeps
tau on the frozen holdout for the shipping model and writes a CSV, so the app can
choose a gate with an explicit cost.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"
CLASSES = {0, 1, 2, 3}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="rfdetr-s+pearfix-emb,rfdetr-m+pearfix-emb")
    p.add_argument("--out", default=str(RESULTS / "empty_gate.csv"))
    args = p.parse_args()

    gt = json.load(open(DATA / "annotations" / "test.json"))
    fruit_ids = {a["image_id"] for a in gt["annotations"] if a["category_id"] in CLASSES}
    all_ids = {im["id"] for im in gt["images"]}
    empty_ids = all_ids - fruit_ids
    rows = []
    for model in [m.strip() for m in args.models.split(",")]:
        preds = json.load(open(RESULTS / "preds" / f"{model}_test.json"))
        conf = json.load(open(RESULTS / f"{model}.json"))["row"]["conf"]
        max_score = defaultdict(float)
        boxes = defaultdict(int)
        for q in preds:
            if q["category_id"] not in CLASSES:
                continue
            max_score[q["image_id"]] = max(max_score[q["image_id"]], q["score"])
            if q["score"] >= conf:
                boxes[q["image_id"]] += 1
        for i in range(0, 101, 5):
            tau = i / 100
            kept_fruit = sum(1 for g in fruit_ids if max_score[g] >= tau) / max(len(fruit_ids), 1)
            kept_empty = [g for g in empty_ids if max_score[g] >= tau]
            fp = sum(boxes[g] for g in kept_empty)
            fp_img = fp / max(len(empty_ids), 1)
            fp_rate = sum(boxes[g] > 0 for g in kept_empty) / max(len(empty_ids), 1)
            rows.append(dict(model=model, tau=tau, fruit_scene_recall=kept_fruit,
                             empty_fp_per_image=fp_img, empty_fp_rate=fp_rate,
                             empty_images_shown=len(kept_empty)))
    out = Path(args.out)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    for model in {r["model"] for r in rows}:
        sub = [r for r in rows if r["model"] == model]
        pick = min(sub, key=lambda r: (abs(r["fruit_scene_recall"] - 0.95),
                                       r["empty_fp_per_image"]))
        base = next(r for r in sub if r["tau"] == 0)
        print(f"{model}: no gate FP/img {base['empty_fp_per_image']:.3f} -> "
              f"tau={pick['tau']:.2f} FP/img {pick['empty_fp_per_image']:.3f}, "
              f"fruit scenes kept {pick['fruit_scene_recall']:.3f}")


if __name__ == "__main__":
    main()
