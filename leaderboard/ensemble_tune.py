"""Fit per-class, per-model ensemble weights on the dev split.

The dev split is carved from the train pool and never used for threshold tuning
or the final report. Weights multiply each model's scores before class-wise NMS;
coordinate ascent maximises AP50 for every class independently.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.ensembles import nms, score  # noqa: E402
from leaderboard.evaluate import iou  # noqa: E402
from leaderboard.models import ALL, MODELS  # noqa: E402
from leaderboard.run import DATA, RESULTS, load_gt, predict  # noqa: E402

GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
FLOOR = 0.01


def ap50(gt, preds, cid):
    """Fast single-class AP50 for weight search."""
    gt_by = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] == cid:
            x, y, w, h = a["bbox"]
            gt_by[a["image_id"]].append([x, y, x + w, y + h])
    pr_by = defaultdict(list)
    for p in preds:
        if p["category_id"] == cid:
            x, y, w, h = p["bbox"]
            pr_by[p["image_id"]].append((p["score"], [x, y, x + w, y + h]))
    records = []
    for iid in set(gt_by) | set(pr_by):
        boxes = gt_by.get(iid, [])
        used = [False] * len(boxes)
        for s, pb in sorted(pr_by.get(iid, []), reverse=True):
            best, best_iou = -1, 0.5
            for j, gb in enumerate(boxes):
                if not used[j]:
                    v = iou(pb, gb)
                    if v >= best_iou:
                        best, best_iou = j, v
            if best >= 0:
                used[best] = True
                records.append((s, 1))
            else:
                records.append((s, 0))
    if not records:
        return 0.0
    records.sort(key=lambda r: r[0], reverse=True)
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([1 - r[1] for r in records])
    recall = tp / max(sum(len(v) for v in gt_by.values()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    # All-point interpolation, the same shape pycocotools uses.
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def merge_class(weights, split, cid):
    """Weighted union of boxes for one class, after NMS."""
    out = []
    for model, by_class in weights.items():
        w = by_class.get(cid, 1.0)
        if w <= 0:
            continue
        path = RESULTS / "preds" / f"{model}_{split}.json"
        if not path.exists():
            continue
        for p in json.load(open(path)):
            if p["category_id"] == cid and p["score"] >= FLOOR:
                q = dict(p)
                q["score"] = min(1.0, float(p["score"]) * w)
                out.append(q)
    return nms(out)


def fit():
    dev = load_gt("dev")
    # Only models with a finished val/test row are eligible. A model that was
    # run on dev but not on val/test would make the weights and the final score
    # disagree.
    available = {m for m in MODELS
                 if MODELS[m].get("commercial", True) and (RESULTS / f"{m}.json").exists()}
    support = {}
    for cid, name in enumerate(ALL):
        support[cid] = [m for m, spec in MODELS.items()
                        if name in spec["classes"] and m in available]
    for m in available:
        predict(m, "dev", FLOOR)

    weights = {m: {} for m in MODELS}
    for cid, name in enumerate(ALL):
        models = support[cid]
        # Start from equal weights, then improve one model at a time.
        w = {m: 1.0 for m in models}
        for _ in range(2):
            for m in models:
                best_w, best_score = w[m], -1.0
                for cand in GRID:
                    trial = dict(w)
                    trial[m] = cand
                    preds = []
                    for mm, ww in trial.items():
                        if ww <= 0:
                            continue
                        for p in json.load(open(RESULTS / "preds" / f"{mm}_dev.json")):
                            if p["category_id"] == cid and p["score"] >= FLOOR:
                                q = dict(p)
                                q["score"] = min(1.0, float(p["score"]) * ww)
                                preds.append(q)
                    s = ap50(dev, nms(preds), cid)
                    if s > best_score:
                        best_w, best_score = cand, s
                w[m] = best_w
        for m in models:
            weights[m][cid] = w[m]
        print(f"{name}: " + ", ".join(f"{m}={w[m]:.2f}" for m in models))

    json.dump(weights, open(RESULTS / "ens_weighted_weights.json", "w"), indent=1)

    val, test = [], []
    for cid in range(len(ALL)):
        val += merge_class(weights, "val", cid)
        test += merge_class(weights, "test", cid)
    row = score("ens_weighted", val, test, ALL, True)

    path = RESULTS / "leaderboard.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and "model" in old:
        old = old[~old.model.isin([row["model"]])]
    pd.concat([old, pd.DataFrame([row])]).sort_values("mAP50_3", ascending=False).to_csv(path, index=False)
    print(json.dumps(row, indent=1, default=str))


if __name__ == "__main__":
    fit()
