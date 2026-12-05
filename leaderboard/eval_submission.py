"""Evaluate a detector on the 200-photo submission set.

The benchmark runner only knows the internal fruitbench annotations. The
submission set is a separate YOLO tree, so this script builds a matching COCO
view on the fly and reuses the same metric code.

Usage:
  python leaderboard/eval_submission.py --model rfdetr-m-ft
  python leaderboard/eval_submission.py --model rfdetr-m-ft --split train
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import evaluate  # noqa: E402
from leaderboard.models import ALL, build  # noqa: E402

SUB = ROOT / "data" / "submission"
RESULTS = ROOT / "results"


def load_gt(split):
    img_dir = SUB / "images" / split
    lbl_dir = SUB / "labels" / split
    images, annotations = [], []
    ann_id = 1
    for img in sorted(img_dir.glob("*")):
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            continue
        with Image.open(img) as im:
            w, h = im.size
        images.append(dict(id=ann_id, file_name=str(img.relative_to(SUB)),
                           width=w, height=h, source="submission"))
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cid, x, y, bw, bh = int(parts[0]), *[float(v) for v in parts[1:]]
            annotations.append(dict(
                id=len(annotations) + 1, image_id=ann_id, category_id=cid,
                bbox=[(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h],
                area=bw * w * bh * h, iscrowd=0))
        ann_id += 1
    return dict(info={}, images=images, annotations=annotations,
                categories=[dict(id=i, name=n) for i, n in enumerate(ALL)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="rfdetr-m-ft")
    p.add_argument("--split", default="val")
    p.add_argument("--conf", type=float, default=None)
    args = p.parse_args()

    row_path = RESULTS / f"{args.model}.json"
    conf = args.conf
    if conf is None and row_path.exists():
        conf = float(json.load(open(row_path))["row"]["conf"])
    conf = 0.40 if conf is None else conf

    gt = load_gt(args.split)
    detector = build(args.model)
    name2id = {c["name"]: c["id"] for c in gt["categories"]}
    preds, times = [], []
    for rec in tqdm(gt["images"], desc=f"{args.model}/{args.split}"):
        path = SUB / rec["file_name"]
        t0 = time.perf_counter()
        boxes = detector.predict(path, conf=0.01)
        times.append((time.perf_counter() - t0) * 1000)
        for b in sorted(boxes, key=lambda x: x["score"], reverse=True)[:100]:
            if b["score"] < conf:
                continue
            x1, y1, x2, y2 = b["box"]
            x1, x2 = max(0, x1), min(rec["width"], x2)
            y1, y2 = max(0, y1), min(rec["height"], y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            preds.append(dict(image_id=rec["id"], category_id=name2id[b["label"]],
                              bbox=[x1, y1, x2 - x1, y2 - y1],
                              score=float(b["score"])))
    full = evaluate(gt, preds, ALL, conf)
    out = dict(model=args.model, split=args.split, conf=conf,
               images=len(gt["images"]), boxes=len(gt["annotations"]),
               mAP50=full["mAP50"], mAP50_95=full["mAP50_95"],
               precision=full["precision"], recall=full["recall"],
               macro_f1=full["macro_f1"], mae=full["mae"],
               per_class=full["per_class"], per_class_ap=full["per_class_ap"],
               latency_ms=sum(times) / len(times) if times else None)
    json.dump(out, open(RESULTS / f"submission_{args.split}_{args.model}.json", "w"),
              indent=1)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in {"per_class", "per_class_ap"}}, indent=1))
    print("per class", {k: round(v["f1"], 3) for k, v in full["per_class"].items()})
    print("AP50", {k: round(v["mAP50"], 3) for k, v in full["per_class_ap"].items()})


if __name__ == "__main__":
    main()
