"""COCO-style detection metrics plus the per-class metrics required by the task.

mAP50 / mAP50:95 come from pycocotools. Precision, recall, F1, matched-box IoU and
count MAE are computed at one fixed confidence threshold and IoU 0.5. Image-level
ROC-AUC measures presence vs empty/other-fruit scenes and is threshold-free.
"""
import copy
import contextlib
import io
import json
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.metrics import roc_auc_score


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xywh_to_xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def eval_coco(gt, preds, class_names):
    """Return mAP metrics for the requested classes."""
    gt = copy.deepcopy(gt)
    ids = {c["id"] for c in gt["categories"] if c["name"] in class_names}
    gt["categories"] = [c for c in gt["categories"] if c["id"] in ids]
    gt["annotations"] = [a for a in gt["annotations"] if a["category_id"] in ids]
    img_ids = {im["id"] for im in gt["images"]}
    preds = [p for p in preds if p["category_id"] in ids and p["image_id"] in img_ids]
    cat_ids = sorted(ids)
    img_ids = sorted(img_ids)

    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    if not preds:
        return dict(mAP50=0.0, mAP50_95=0.0, mAP75=0.0, mAP90=0.0, per_class_ap={})
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(preds)
        e = COCOeval(coco, dt, "bbox")
        e.params.imgIds = img_ids
        e.params.catIds = cat_ids
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
        e.accumulate()

    # Do not let summarize() print; read the arrays directly.
    # T = 0.50, 0.55, ..., 0.95; index 0 is 0.50, 5 is 0.75, 8 is 0.90.
    prec = e.eval["precision"]  # [T, R, K, A, M]
    out = {}
    for key, t in (("mAP50_95", None), ("mAP50", 0), ("mAP75", 5), ("mAP90", 8)):
        vals = []
        for k in range(len(cat_ids)):
            p = prec[:, :, k, 0, 2] if t is None else prec[t, :, k, 0, 2]
            p = p[p > -1]
            vals.append(float(p.mean()) if len(p) else None)
        out[key] = float(np.mean([v for v in vals if v is not None])) if any(v is not None for v in vals) else 0.0
    names = {c["id"]: c["name"] for c in gt["categories"]}
    out["per_class_ap"] = {}
    for k, cid in enumerate(cat_ids):
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        if len(p):
            out["per_class_ap"][names[cid]] = dict(
                mAP50=float(prec[0, :, k, 0, 2][prec[0, :, k, 0, 2] > -1].mean()),
                mAP50_95=float(p.mean()),
                mAP75=float(prec[5, :, k, 0, 2][prec[5, :, k, 0, 2] > -1].mean()),
                mAP90=float(prec[8, :, k, 0, 2][prec[8, :, k, 0, 2] > -1].mean()))
    return out


def eval_prf(gt, preds, class_names, conf=0.25, iou_thr=0.5):
    """Per-class precision/recall/F1 and count MAE at a fixed threshold."""
    cats = {c["id"]: c["name"] for c in gt["categories"] if c["name"] in class_names}
    gt_ids = {im["id"] for im in gt["images"]}
    gt_by = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in cats:
            gt_by[(a["image_id"], a["category_id"])].append(xywh_to_xyxy(a["bbox"]))
    pr_by = defaultdict(list)
    for p in preds:
        if p["image_id"] not in gt_ids:
            continue
        if p["category_id"] in cats and p["score"] >= conf:
            pr_by[(p["image_id"], p["category_id"])].append((p["score"], xywh_to_xyxy(p["bbox"])))

    stats = {cid: dict(tp=0, fp=0, fn=0, ious=[]) for cid in cats}
    gt_count = defaultdict(int)
    for (iid, cid), boxes in gt_by.items():
        gt_count[cid] += len(boxes)
    # Predictions on an image with no GT of that class are still false positives.
    for iid, cid in set(gt_by) | set(pr_by):
        boxes = gt_by.get((iid, cid), [])
        preds_i = sorted(pr_by.get((iid, cid), []), reverse=True)
        used = [False] * len(boxes)
        for score, pb in preds_i:
            best, best_iou = -1, iou_thr
            for j, gb in enumerate(boxes):
                if not used[j]:
                    v = iou(pb, gb)
                    if v >= best_iou:
                        best, best_iou = j, v
            if best >= 0:
                used[best] = True
                stats[cid]["tp"] += 1
                stats[cid]["ious"].append(best_iou)
            else:
                stats[cid]["fp"] += 1
        stats[cid]["fn"] += sum(not u for u in used)

    per_class, f1s = {}, []
    for cid, s in stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        mean_iou = float(np.mean(s["ious"])) if s["ious"] else 0.0
        # IoU mass over all GT boxes: a miss contributes zero. This is harsher
        # than mean IoU of TPs and is closer to "how well are all objects boxed".
        mean_iou_gt = float(np.sum(s["ious"]) / gt_count[cid]) if gt_count[cid] else 0.0
        per_class[cats[cid]] = dict(precision=prec, recall=rec, f1=f1,
                                    tp=tp, fp=fp, fn=fn, gt=gt_count[cid],
                                    mean_iou=mean_iou, mean_iou_gt=mean_iou_gt)
        if gt_count[cid]:
            f1s.append(f1)

    # The task defines MAE per class, then averages the four class errors.
    # Do not use the total number of fruits on the image.
    ids = [im["id"] for im in gt["images"]]
    for cid, name in cats.items():
        n_gt = defaultdict(int)
        n_pr = defaultdict(int)
        for a in gt["annotations"]:
            if a["category_id"] == cid:
                n_gt[a["image_id"]] += 1
        for p in preds:
            if p["category_id"] == cid and p["score"] >= conf:
                n_pr[p["image_id"]] += 1
        per_class[name]["mae"] = float(np.mean([abs(n_pr[i] - n_gt[i]) for i in ids])) if ids else 0.0
    mae = float(np.mean([v["mae"] for v in per_class.values()]))

    return dict(precision=float(np.mean([v["precision"] for v in per_class.values()])),
                recall=float(np.mean([v["recall"] for v in per_class.values()])),
                macro_f1=float(np.mean(f1s)) if f1s else 0.0,
                mean_iou=float(np.mean([v["mean_iou"] for v in per_class.values()
                                        if v["gt"]])) if f1s else 0.0,
                mean_iou_gt=float(np.mean([v["mean_iou_gt"] for v in per_class.values()
                                           if v["gt"]])) if f1s else 0.0,
                mae=mae, per_class=per_class)


def tune(gt, preds, class_names, lo=0.01, hi=0.95, step=0.01):
    """Pick the confidence threshold that maximises macro F1 on the dev split.

    Greedy matching is stable under a confidence sweep: a prediction's match
    only depends on higher-scoring predictions. So we match once and then count
    matched/unmatched scores per class for every threshold. This is equivalent
    to calling `eval_prf` for each threshold, but ~50x faster on 100k boxes.
    """
    cats = {c["id"]: c["name"] for c in gt["categories"] if c["name"] in class_names}
    gt_by = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in cats:
            gt_by[(a["image_id"], a["category_id"])].append(xywh_to_xyxy(a["bbox"]))
    pr_by = defaultdict(list)
    for p in preds:
        if p["category_id"] in cats:
            pr_by[(p["image_id"], p["category_id"])].append(
                (p["score"], xywh_to_xyxy(p["bbox"])))

    gt_count = defaultdict(int)
    for (_, cid), boxes in gt_by.items():
        gt_count[cid] += len(boxes)
    matched, unmatched = defaultdict(list), defaultdict(list)
    for key in set(gt_by) | set(pr_by):
        boxes = gt_by.get(key, [])
        used = [False] * len(boxes)
        for score, pb in sorted(pr_by.get(key, []), reverse=True):
            best, best_iou = -1, 0.5
            for j, gb in enumerate(boxes):
                if not used[j]:
                    v = iou(pb, gb)
                    if v >= best_iou:
                        best, best_iou = j, v
            if best >= 0:
                used[best] = True
                matched[key[1]].append(score)
            else:
                unmatched[key[1]].append(score)

    match = {cid: np.sort(np.array(v, dtype=np.float64))[::-1]
             for cid, v in matched.items()}
    miss = {cid: np.sort(np.array(v, dtype=np.float64))[::-1]
            for cid, v in unmatched.items()}
    best = (-1.0, None)
    for conf in np.arange(lo, hi + 1e-9, step):
        f1s = []
        for cid in cats:
            tp = int(np.searchsorted(-match.get(cid, np.empty(0)), -conf, side="right"))
            fp = int(np.searchsorted(-miss.get(cid, np.empty(0)), -conf, side="right"))
            fn = gt_count[cid] - tp
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            if gt_count[cid]:
                f1s.append(f1)
        macro = float(np.mean(f1s)) if f1s else 0.0
        if macro >= best[0]:
            best = (macro, float(conf))
    return best[1]


def empty_metrics(gt, preds, class_names, conf=0.25):
    """False-positive behaviour on scenes with no target objects."""
    names = {c["id"]: c["name"] for c in gt["categories"] if c["name"] in class_names}
    cats = set(names)
    ids = [im["id"] for im in gt["images"]]
    counts = {i: 0 for i in ids}
    by_class = {name: 0 for name in names.values()}
    max_score = {i: 0.0 for i in ids}
    for p in preds:
        if p["image_id"] in counts and p["category_id"] in cats:
            max_score[p["image_id"]] = max(max_score[p["image_id"]], float(p["score"]))
            if p["score"] >= conf:
                counts[p["image_id"]] += 1
                by_class[names[p["category_id"]]] += 1
    n = len(ids) or 1
    scores = np.array(list(max_score.values()), dtype=float)
    return dict(empty_images=len(ids),
                empty_fp_total=int(sum(counts.values())),
                empty_fp_per_image=sum(counts.values()) / n,
                empty_fp_rate=sum(c > 0 for c in counts.values()) / n,
                empty_images_with_fp=int(sum(c > 0 for c in counts.values())),
                empty_fp_by_class=by_class,
                empty_max_score_mean=float(scores.mean()) if len(scores) else 0.0,
                empty_max_score_p90=float(np.percentile(scores, 90)) if len(scores) else 0.0)


def roc_auc(gt, preds, class_names):
    """Image-level presence detection: fruit scene vs empty/other-fruit scene.

    The score is the maximum confidence on the image, so this is threshold-free
    and directly measures the empty-scene risk. It is a ranking metric, not a
    replacement for box mAP.
    """
    cats = {c["id"] for c in gt["categories"] if c["name"] in class_names}
    ids = [im["id"] for im in gt["images"]]
    positive = {i: 0 for i in ids}
    for a in gt["annotations"]:
        if a["category_id"] in cats:
            positive[a["image_id"]] = 1
    score = {i: 0.0 for i in ids}
    for p in preds:
        if p["image_id"] in score and p["category_id"] in cats:
            score[p["image_id"]] = max(score[p["image_id"]], float(p["score"]))
    y = [positive[i] for i in ids]
    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, [score[i] for i in ids]))


def evaluate(gt, preds, class_names, conf):
    out = eval_coco(gt, preds, class_names)
    out.update(eval_prf(gt, preds, class_names, conf=conf))
    out["roc_auc"] = roc_auc(gt, preds, class_names)
    out["images"] = len(gt["images"])
    out["conf"] = conf
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("gt")
    p.add_argument("preds")
    p.add_argument("--classes", nargs="+", default=["apple", "banana", "orange", "pear"])
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()
    gt = json.load(open(args.gt))
    preds = json.load(open(args.preds))
    print(json.dumps(evaluate(gt, preds, args.classes, args.conf), indent=2))
