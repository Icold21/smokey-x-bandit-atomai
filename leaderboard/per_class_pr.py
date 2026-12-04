"""Per-class precision-recall curves and per-class confidence thresholds.

Tune each class threshold on `val_tune`, then evaluate the frozen holdout once.
Threshold-free curves are also written for diagnostics and plotted.

Usage:
  python leaderboard/per_class_pr.py --model rfdetr-m
  python leaderboard/per_class_pr.py --model rfdetr-m+pearfix-emb
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"
CLASSES = ["apple", "banana", "orange", "pear"]
NAME2ID = {n: i for i, n in enumerate(CLASSES)}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def match_records(gt, preds, cid, iou_thr=0.5, score_floor=0.0):
    """Return (score, tp) for every prediction of one class at IoU 0.50."""
    gt_by = defaultdict(list)
    n_gt = 0
    for a in gt["annotations"]:
        if a["category_id"] == cid:
            gt_by[a["image_id"]].append(xyxy(a["bbox"]))
            n_gt += 1
    pr_by = defaultdict(list)
    for p in preds:
        if p["category_id"] == cid and p["score"] >= score_floor:
            pr_by[p["image_id"]].append((float(p["score"]), xyxy(p["bbox"])))
    records = []
    for iid in set(gt_by) | set(pr_by):
        boxes = gt_by.get(iid, [])
        used = [False] * len(boxes)
        for score, pb in sorted(pr_by.get(iid, []), reverse=True):
            best, best_iou = -1, iou_thr
            for j, gb in enumerate(boxes):
                if not used[j]:
                    v = iou(pb, gb)
                    if v >= best_iou:
                        best, best_iou = j, v
            if best >= 0:
                used[best] = True
                records.append((score, 1))
            else:
                records.append((score, 0))
    return records, n_gt


def curve(gt, preds, cid):
    records, n_gt = match_records(gt, preds, cid)
    if not records or not n_gt:
        return dict(scores=np.array([1.0]), precision=np.array([1.0]),
                    recall=np.array([0.0]), ap=0.0, best_f1=0.0, best_thr=1.0), records
    records.sort(key=lambda r: r[0], reverse=True)
    scores, precision, recall = [], [], []
    tp = fp = 0
    i = 0
    while i < len(records):
        score = records[i][0]
        while i < len(records) and records[i][0] == score:
            tp += records[i][1]
            fp += 1 - records[i][1]
            i += 1
        scores.append(score)
        precision.append(tp / max(tp + fp, 1))
        recall.append(tp / n_gt)
    scores = np.array(scores)
    precision = np.array(precision)
    recall = np.array(recall)

    # All-point interpolated AP, same shape pycocotools uses.
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = int(np.argmax(f1))
    return dict(scores=scores, precision=precision, recall=recall, ap=ap,
                best_f1=float(f1[k]), best_thr=float(scores[k])), records


def eval_thresholds(gt, preds, thresholds):
    """Per-class P/R/F1 with one confidence threshold per class."""
    gt_by = defaultdict(list)
    gt_count = defaultdict(int)
    for a in gt["annotations"]:
        cid = a["category_id"]
        gt_by[(a["image_id"], cid)].append(xyxy(a["bbox"]))
        gt_count[cid] += 1
    pr_by = defaultdict(list)
    for p in preds:
        cid = p["category_id"]
        if p["score"] >= thresholds[cid]:
            pr_by[(p["image_id"], cid)].append((p["score"], xyxy(p["bbox"])))
    stats = {cid: dict(tp=0, fp=0, fn=0) for cid in range(4)}
    for iid, cid in set(gt_by) | set(pr_by):
        boxes = gt_by.get((iid, cid), [])
        used = [False] * len(boxes)
        for score, pb in sorted(pr_by.get((iid, cid), []), reverse=True):
            best, best_iou = -1, 0.5
            for j, gb in enumerate(boxes):
                if not used[j]:
                    v = iou(pb, gb)
                    if v >= best_iou:
                        best, best_iou = j, v
            if best >= 0:
                used[best] = True
                stats[cid]["tp"] += 1
            else:
                stats[cid]["fp"] += 1
        stats[cid]["fn"] += sum(not u for u in used)
    out = {}
    for cid, s in stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[CLASSES[cid]] = dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec)
                                 if prec + rec else 0.0, tp=tp, fp=fp, fn=fn,
                                 gt=gt_count[cid])
    out["macro_f1"] = float(np.mean([v["f1"] for v in out.values()]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="rfdetr-m")
    p.add_argument("--split", default="test")
    args = p.parse_args()

    val = json.load(open(DATA / "annotations" / "val_tune.json"))
    test = json.load(open(DATA / "annotations" / f"{args.split}.json"))
    val_preds = json.load(open(RESULTS / "preds" / f"{args.model}_val_tune.json"))
    test_preds = json.load(open(RESULTS / "preds" / f"{args.model}_{args.split}.json"))

    thresholds = {}
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, name in zip(axes.ravel(), CLASSES):
        cid = NAME2ID[name]
        val_c, _ = curve(val, val_preds, cid)
        test_c, _ = curve(test, test_preds, cid)
        thresholds[cid] = val_c["best_thr"]
        rows.append(dict(split=args.split, model=args.model, **{
            "class": name,
            "ap50": test_c["ap"],
            "val_best_f1": val_c["best_f1"],
            "threshold": val_c["best_thr"],
            "test_best_f1": test_c["best_f1"],
        }))
        ax.plot(test_c["recall"], test_c["precision"], label=f"AP50 {test_c['ap']:.3f}")
        ax.set_title(f"{name}: AP50 {test_c['ap']:.3f}, thr {val_c['best_thr']:.2f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left")
    fig.suptitle(f"{args.model}: per-class PR at IoU 0.50 on {args.split}")
    fig.tight_layout()
    png = RESULTS / f"pr_{args.model.replace('+', '_')}.png"
    fig.savefig(png, dpi=150)

    csv_path = RESULTS / f"pr_{args.model.replace('+', '_')}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    base_row = json.load(open(RESULTS / f"{args.model}.json"))["row"]
    global_conf = base_row["conf"]
    global_metrics = eval_thresholds(test, test_preds, {cid: global_conf for cid in range(4)})
    per_metrics = eval_thresholds(test, test_preds, thresholds)

    print(f"model {args.model}, split {args.split}")
    print(f"{'class':8s} {'AP50':>6s} {'valF1':>6s} {'thr':>5s} {'testP':>6s} "
          f"{'testR':>6s} {'testF1':>7s} {'globalF1':>9s}")
    for name in CLASSES:
        cid = NAME2ID[name]
        pm = per_metrics[name]
        gm = global_metrics[name]
        print(f"{name:8s} {next(r['ap50'] for r in rows if r['class'] == name):6.3f} "
              f"{next(r['val_best_f1'] for r in rows if r['class'] == name):6.3f} "
              f"{thresholds[cid]:5.2f} {pm['precision']:6.3f} {pm['recall']:6.3f} "
              f"{pm['f1']:7.3f} {gm['f1']:9.3f}")
    print(f"macro F1: per-class {per_metrics['macro_f1']:.3f} vs "
          f"global {global_metrics['macro_f1']:.3f} (conf {global_conf:.2f})")
    print("wrote", png)
    print("wrote", csv_path)

    json.dump(dict(model=args.model, split=args.split,
                   thresholds={CLASSES[cid]: thresholds[cid] for cid in thresholds},
                   per_class=per_metrics, global_conf=global_conf,
                   global_per_class=global_metrics),
              open(RESULTS / f"per_class_thresholds_{args.model.replace('+', '_')}.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
