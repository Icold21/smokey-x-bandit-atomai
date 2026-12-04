"""Diagnose pear: are the boxes missing, or is the class head wrong?

Uses cached test predictions; no model is re-run. Class-agnostic coverage at
IoU 0.50 shows whether the detector found the fruit at all. Pear-only coverage
shows whether the pear prompt/head fired.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import iou  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"


def coverage(preds, pear_gt, allowed):
    covered = 0
    for iid, boxes in pear_gt.items():
        ps = [p for p in preds if p["image_id"] == iid and p["category_id"] in allowed]
        used = [False] * len(boxes)
        for p in sorted(ps, key=lambda p: p["score"], reverse=True):
            x, y, w, h = p["bbox"]
            pb = [x, y, x + w, y + h]
            best, best_iou = -1, 0.5
            for j, gb in enumerate(boxes):
                if not used[j]:
                    v = iou(pb, gb)
                    if v >= best_iou:
                        best, best_iou = j, v
            if best >= 0:
                used[best] = True
        covered += sum(used)
    return covered


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="yoloworld-l,grounding-dino-t")
    p.add_argument("--split", default="test")
    args = p.parse_args()

    gt = json.load(open(DATA / "annotations" / f"{args.split}.json"))
    pear_gt = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] == 3:
            x, y, w, h = a["bbox"]
            pear_gt[a["image_id"]].append([x, y, x + w, y + h])
    # "on a pear image" means the image actually contains a pear GT box, not
    # "comes from pear640": after the expansion gtekx9 and LVIS also supply pear.
    pear_imgs = set(pear_gt)
    total = sum(len(v) for v in pear_gt.values())
    print(f"pear images {len(pear_imgs)} boxes {total}")

    for model in [m.strip() for m in args.models.split(",")]:
        path = RESULTS / "preds" / f"{model}_{args.split}.json"
        if not path.exists():
            print(f"{model}: no cached predictions")
            continue
        preds = json.load(open(path))
        any_cov = coverage(preds, pear_gt, {0, 1, 2, 3})
        pear_cov = coverage(preds, pear_gt, {3})
        on = sum(1 for q in preds if q["category_id"] == 3 and q["image_id"] in pear_imgs)
        off = sum(1 for q in preds if q["category_id"] == 3 and q["image_id"] not in pear_imgs)
        print(f"{model}: any-class {any_cov}/{total} ({any_cov/total:.1%}), "
              f"pear-only {pear_cov}/{total} ({pear_cov/total:.1%}), "
              f"pear boxes on pear images {on}, off pear images {off}")


if __name__ == "__main__":
    main()
