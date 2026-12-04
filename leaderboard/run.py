"""Run open detectors on the frozen benchmark and write a leaderboard."""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import empty_metrics, evaluate, tune  # noqa: E402
from leaderboard.models import ALL, COCO3, MODELS, build  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"


def load_gt(split):
    return json.load(open(DATA / "annotations" / f"{split}.json"))


def nms(boxes, thr=0.5):
    """Class-wise NMS; DETR-style models can emit duplicate queries."""
    keep = []
    for b in sorted(boxes, key=lambda x: x["score"], reverse=True):
        if any(b["label"] == k["label"] and _iou(b["box"], k["box"]) >= thr for k in keep):
            continue
        keep.append(b)
    return keep


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def predict(model_name, split, floor, limit=None, force=False):
    pred_path = RESULTS / "preds" / f"{model_name}_{split}.json"
    meta_path = RESULTS / "preds" / f"{model_name}_{split}.meta.json"
    if pred_path.exists() and not force:
        return json.load(open(pred_path)), json.load(open(meta_path))

    gt = load_gt(split)
    detector = build(model_name)
    name2id = {c["name"]: c["id"] for c in gt["categories"]}
    images = gt["images"][:limit] if limit else gt["images"]
    preds, times = [], []
    for i, rec in enumerate(tqdm(images, desc=f"{model_name}/{split}")):
        path = DATA / "images" / rec["file_name"]
        t0 = time.perf_counter()
        try:
            boxes = sorted(detector.predict(path, conf=floor),
                           key=lambda b: b["score"], reverse=True)[:100]
            boxes = nms(boxes)
        except Exception as exc:  # keep the run alive on a single bad image
            print(f"  ! {rec['file_name']}: {exc}")
            boxes = []
        if i >= 2:
            times.append((time.perf_counter() - t0) * 1000)
        boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)[:100]
        for b in boxes:
            x1, y1, x2, y2 = b["box"]
            x1, x2 = max(0, x1), min(rec["width"], x2)
            y1, y2 = max(0, y1), min(rec["height"], y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            preds.append(dict(image_id=rec["id"], category_id=name2id[b["label"]],
                              bbox=[x1, y1, x2 - x1, y2 - y1], score=float(b["score"])))
    meta = dict(latency_ms=sum(times) / len(times) if times else None, images=len(images))
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(preds, open(pred_path, "w"))
    json.dump(meta, open(meta_path, "w"))
    return preds, meta


def run_one(name, floor, limit, force):
    spec = MODELS[name]
    classes = spec["classes"]
    tune_split = "val_tune" if (DATA / "annotations" / "val_tune.json").exists() else "val"
    # Only the tuning view is needed for the threshold; predicting full `val`
    # wastes GPU time on the banana-heavy LVIS slice.
    val_preds, _ = predict(name, tune_split, floor, limit, force)
    conf = tune(load_gt(tune_split), val_preds, classes)
    test_preds, meta = predict(name, "test", floor, limit, force)
    # Dev is only used to fit ensemble weights; it never touches val/test.
    if (DATA / "annotations" / "dev.json").exists():
        predict(name, "dev", floor, limit, force)

    common = evaluate(load_gt("test"), test_preds, COCO3, conf)
    full = evaluate(load_gt("test"), test_preds, ALL, conf)

    hard_gt = load_gt("hard") if (DATA / "annotations/hard.json").exists() else None
    hard3 = evaluate(hard_gt, test_preds, COCO3, conf) if hard_gt else {}
    hard4 = evaluate(hard_gt, test_preds, ALL, conf) if hard_gt else {}
    empty = empty_metrics(load_gt("empty"), test_preds, ALL, conf) if (DATA / "annotations/empty.json").exists() else {}
    pear = full["per_class"].get("pear", {})
    row = dict(
        model=name, kind=spec["kind"], open_vocab=spec["open_vocab"],
        commercial=spec.get("commercial", True), conf=round(conf, 2),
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
        empty_fp_rate=empty.get("empty_fp_rate"), empty_images=empty.get("empty_images"),
        empty_fp_total=empty.get("empty_fp_total"),
        pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
        pear_f1=pear.get("f1"), pear_mean_iou=pear.get("mean_iou"),
        latency_ms=meta.get("latency_ms"),
    )
    RESULTS.mkdir(exist_ok=True)
    json.dump(dict(row=row, per_class=full["per_class"], ap=full["per_class_ap"],
                   common=common, full=full, hard3=hard3, hard4=hard4, empty=empty),
              open(RESULTS / f"{name}.json", "w"), indent=1)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="all")
    p.add_argument("--floor", type=float, default=0.01)
    p.add_argument("--limit", type=int, default=None, help="debug: first N images per split")
    p.add_argument("--force", action="store_true", help="ignore cached predictions")
    args = p.parse_args()

    names = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",")]
    rows = [run_one(n, args.floor, args.limit, args.force) for n in names]
    if args.limit:
        print(pd.DataFrame(rows).to_string(index=False))
        return

    path = RESULTS / "leaderboard.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and "model" in old:
        old = old[~old.model.isin([r["model"] for r in rows])]
    df = pd.concat([old, pd.DataFrame(rows)])
    df = df.sort_values("mAP50_3", ascending=False)
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
