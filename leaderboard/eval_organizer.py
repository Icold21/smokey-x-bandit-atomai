"""Evaluate a shipping model on the organisers' held-out fruit set.

The organiser archive contains COCO annotations for 367 images: 287 original
photos plus 80 augmented copies (``aug_*`` filenames). The archive's own
``info.augmentation.split_note`` says to evaluate on the original, unaugmented
images, so ``aug_*`` is skipped by default.

This is a prediction-only pass: the model, preprocessing, NMS and confidence
threshold are the ones frozen before the set was published. Nothing is tuned
here. The frozen working point is read from ``results/<model>.json`` (0.41 for
``rfdetr-m-ft``); COCO AP is threshold-free.

Usage:
    python leaderboard/eval_organizer.py --data /path/to/to_test \
        --model rfdetr-m-ft --write
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import evaluate  # noqa: E402
from leaderboard.models import ALL, build  # noqa: E402
from leaderboard.run import nms  # noqa: E402

RESULTS = ROOT / "results"


def load_subset(data_dir, include_aug=False):
    payload = json.load(open(data_dir / "annotations.json", encoding="utf-8"))
    images = payload["images"]
    if not include_aug:
        images = [im for im in images
                  if not Path(im["file_name"]).name.startswith("aug_")]
    ids = {im["id"] for im in images}
    annotations = [a for a in payload["annotations"] if a["image_id"] in ids]
    subset = dict(payload)
    subset["images"] = images
    subset["annotations"] = annotations
    return subset


def predict_all(model_name, data_dir, gt, floor, cache_path=None):
    meta_path = cache_path.with_suffix(".meta.json") if cache_path else None
    if cache_path and cache_path.exists() and meta_path.exists():
        meta = json.load(open(meta_path))
        return json.load(open(cache_path)), meta.get("latency_ms")
    detector = build(model_name)
    name2id = {c["name"]: c["id"] for c in gt["categories"]}
    preds, times = [], []
    for i, rec in enumerate(gt["images"]):
        path = data_dir / rec["file_name"]
        t0 = time.perf_counter()
        try:
            boxes = sorted(detector.predict(path, conf=floor),
                           key=lambda b: b["score"], reverse=True)[:100]
            boxes = nms(boxes)
        except Exception as exc:  # one bad image must not kill the run
            print(f"  ! {rec['file_name']}: {exc}")
            boxes = []
        if i >= 2:
            times.append((time.perf_counter() - t0) * 1000)
        boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)[:100]
        for b in boxes:
            x1, y1, x2, y2 = b["box"]
            x1, x2 = max(0.0, x1), min(rec["width"], x2)
            y1, y2 = max(0.0, y1), min(rec["height"], y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            preds.append(dict(image_id=rec["id"], category_id=name2id[b["label"]],
                              bbox=[x1, y1, x2 - x1, y2 - y1],
                              score=float(b["score"])))
    latency = float(np.mean(times)) if times else None
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(preds, open(cache_path, "w"))
        json.dump(dict(latency_ms=latency, images=len(gt["images"])),
                  open(meta_path, "w"))
    return preds, latency


def count_metrics(gt, preds, conf):
    """Per-class and total count errors on the evaluated images."""
    cats = {c["id"]: c["name"] for c in gt["categories"]}
    ids = [im["id"] for im in gt["images"]]
    gt_counts = {i: {name: 0 for name in cats.values()} for i in ids}
    pr_counts = {i: {name: 0 for name in cats.values()} for i in ids}
    for a in gt["annotations"]:
        if a["image_id"] in gt_counts and a["category_id"] in cats:
            gt_counts[a["image_id"]][cats[a["category_id"]]] += 1
    for p in preds:
        if p["image_id"] in pr_counts and p["category_id"] in cats and p["score"] >= conf:
            pr_counts[p["image_id"]][cats[p["category_id"]]] += 1
    per_class = {}
    for name in cats.values():
        errors = [abs(pr_counts[i][name] - gt_counts[i][name]) for i in ids]
        per_class[name] = float(np.mean(errors)) if errors else 0.0
    total_errors = [abs(sum(pr_counts[i].values()) - sum(gt_counts[i].values())) for i in ids]
    exact = sum(pr_counts[i] == gt_counts[i] for i in ids) / len(ids) if ids else 0.0
    return dict(per_class=per_class,
                macro=float(np.mean(list(per_class.values()))) if per_class else 0.0,
                total=float(np.mean(total_errors)) if total_errors else 0.0,
                exact_image_accuracy=exact,
                gt_boxes=len(gt["annotations"]),
                pred_boxes_at_conf=sum(1 for p in preds if p["score"] >= conf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with annotations.json and images/")
    ap.add_argument("--model", default="rfdetr-m-ft")
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--conf", type=float, default=None,
                    help="working point; default: results/<model>.json row.conf")
    ap.add_argument("--include-aug", action="store_true",
                    help="also score the 80 augmented copies (not the primary view)")
    ap.add_argument("--clean", action="store_true",
                    help="drop organiser photos whose dHash is <=8 bits from an "
                         "internal benchmark image (see organizer_overlap.py)")
    ap.add_argument("--overlap", default=str(RESULTS / "organizer_overlap.json"))
    ap.add_argument("--write", action="store_true",
                    help="write results/organizer_<model>.json and update the CSV")
    ap.add_argument("--limit", type=int, default=None, help="debug first N images")
    args = ap.parse_args()

    data_dir = Path(args.data)
    gt = load_subset(data_dir, args.include_aug)

    overlap = None
    if args.clean:
        overlap = json.load(open(args.overlap, encoding="utf-8"))
        drop = {m["organizer"] for m in overlap["matches"]}
        kept = [im for im in gt["images"] if im["file_name"] not in drop]
        ids = {im["id"] for im in kept}
        gt["images"] = kept
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]

    if args.limit:
        gt["images"] = gt["images"][:args.limit]
        ids = {im["id"] for im in gt["images"]}
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]

    conf = args.conf
    if conf is None:
        meta = RESULTS / f"{args.model}.json"
        if meta.exists():
            conf = float(json.load(open(meta))["row"].get("conf") or 0.25)
        else:
            conf = 0.25

    suffix = "all" if args.include_aug else "orig"
    cache = RESULTS / "preds" / f"organizer_{args.model}_{suffix}.json"
    if args.limit:
        cache = None
    preds, latency = predict_all(args.model, data_dir, gt, args.floor, cache)

    out = evaluate(gt, preds, ALL, conf)
    counts = count_metrics(gt, preds, conf)
    ann_path = data_dir / "annotations.json"
    ann_hash = hashlib.sha256(ann_path.read_bytes()).hexdigest()
    if args.include_aug:
        subset = "all"
    elif args.clean:
        subset = "clean"
    else:
        subset = "original"
    row = dict(
        model=args.model,
        subset=subset,
        dataset="AtomAI Hack organiser set (to_test)",
        overlap_removed=len(overlap["matches"]) if overlap else 0,
        overlap_threshold=overlap["max_distance"] if overlap else None,
        annotations_sha256=ann_hash,
        images=len(gt["images"]),
        gt_boxes=counts["gt_boxes"],
        conf=round(conf, 2),
        mAP50=out["mAP50"],
        mAP50_95=out["mAP50_95"],
        mAP75=out["mAP75"],
        precision=out["precision"],
        recall=out["recall"],
        macro_f1=out["macro_f1"],
        mean_iou=out["mean_iou"],
        mean_iou_gt=out["mean_iou_gt"],
        mae=counts["macro"],
        count_mae_total=counts["total"],
        exact_image_accuracy=counts["exact_image_accuracy"],
        roc_auc=out["roc_auc"],
        latency_ms=latency,
        preds_at_conf=counts["pred_boxes_at_conf"],
    )
    print(json.dumps(row, indent=2, ensure_ascii=False))
    print("\nper class:")
    print(json.dumps(out["per_class"], indent=2, ensure_ascii=False))
    print("\nper-class AP:")
    print(json.dumps(out["per_class_ap"], indent=2, ensure_ascii=False))

    if not args.write:
        return

    RESULTS.mkdir(exist_ok=True)
    payload = dict(
        row=row,
        protocol=dict(
            annotation="COCO detection, four classes",
            evaluated_images="original, unaugmented images; aug_* copies excluded"
                             if not args.include_aug else "all images, aug_* included",
            floor=args.floor,
            working_point="results/%s.json row.conf, frozen before the set was opened"
                          % args.model,
            tuning="none; prediction-only pass",
            latency="per image, detector inference + NMS, warm-up excluded",
        ),
        per_class=out["per_class"], ap=out["per_class_ap"],
        full=out, counts=counts)
    if args.include_aug:
        name = "organizer_aug"
    elif args.clean:
        name = "organizer_clean"
    else:
        name = "organizer"
    json.dump(payload, open(RESULTS / f"{name}_{args.model}.json", "w"),
              indent=1, ensure_ascii=False)

    if subset == "original":
        import pandas as pd

        csv_path = RESULTS / "leaderboard_organizer.csv"
        old = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
        if len(old) and "subset" in old:
            old = old[old.subset == "original"]
        if len(old) and "model" in old:
            old = old[~((old.model == row["model"]) & (old.subset == row["subset"]))]
        df = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        df = df.sort_values("mAP50", ascending=False)
        df.to_csv(csv_path, index=False)
        print(f"\nwrote {RESULTS / f'{name}_{args.model}.json'} and {csv_path}")
    else:
        print(f"\nwrote {RESULTS / f'{name}_{args.model}.json'} "
              "(secondary view, not the leadership row)")


if __name__ == "__main__":
    main()
