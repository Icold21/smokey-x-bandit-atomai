"""Mine hard training images and build an occluded holdout view.

Hard examples come from `train` only. `val`, `dev` and `test` are never used for
training, so threshold/ensemble/holdout statistics stay clean.

Hardness signals:
- small object: area <2% of the frame or short side <24 px;
- crowded: 5+ target boxes;
- border-truncated: a box touches the image border;
- low contrast: mean <70 or std <25;
- occluded/obstructed: a box overlaps another box by IoU >= 0.30, or by >= 0.15
  with high edge density inside the box (branches/leaves in front).

Outputs:
  data/fruitbench/annotations/hard_train.json   # list of file names + stats
  data/fruitbench/annotations/occluded.json     # fixed test sub-view
  data/fruitbench/hard_train.txt                # one path per line
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
ANN = DATA / "annotations"

OVERLAP_HARD = 0.30
OVERLAP_EDGE = 0.15
EDGE_HIGH = 0.08


def edge_density(gray, box):
    x, y, w, h = [int(round(v)) for v in box]
    x, y = max(0, x), max(0, y)
    w, h = max(1, w), max(1, h)
    crop = gray[y:y + h, x:x + w]
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return 0.0
    gy, gx = np.gradient(crop.astype(np.float32) / 255.0)
    return float(np.hypot(gx, gy).mean())


def max_overlaps(boxes):
    out = []
    for i, (x, y, w, h) in enumerate(boxes):
        best = 0.0
        for j, (x2, y2, w2, h2) in enumerate(boxes):
            if i == j:
                continue
            ix = max(0.0, min(x + w, x2 + w2) - max(x, x2))
            iy = max(0.0, min(y + h, y2 + h2) - max(y, y2))
            inter = ix * iy
            union = w * h + w2 * h2 - inter
            if union > 0:
                best = max(best, inter / union)
        out.append(best)
    return out


def analyze(gt):
    images = {im["id"]: im for im in gt["images"]}
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    rows = {}
    for iid, im in images.items():
        path = DATA / "images" / im["file_name"]
        with Image.open(path) as raw:
            gray = np.asarray(raw.convert("L"), dtype=np.float32)
        h, w = gray.shape
        area = float(w * h)
        boxes = [a["bbox"] for a in by_img[iid]]
        overlaps = max_overlaps(boxes)
        edges = [edge_density(gray, b) for b in boxes]
        small = any((bw * bh) < 0.02 * area or min(bw, bh) < 24
                    for _, _, bw, bh in boxes)
        crowded = len(boxes) >= 5
        border = any(x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
                     for x, y, bw, bh in boxes)
        low = gray.mean() < 70 or gray.std() < 25
        occluded = any(o >= OVERLAP_HARD or (o >= OVERLAP_EDGE and e >= EDGE_HIGH)
                       for o, e in zip(overlaps, edges))
        score = int(small) + int(crowded) + int(border) + int(low) + int(occluded)
        rows[iid] = dict(file_name=im["file_name"], source=im.get("source", ""),
                         boxes=len(boxes), small=small, crowded=crowded,
                         border=border, low=low, occluded=occluded, score=score,
                         hard=score >= 2, max_overlap=max(overlaps) if overlaps else 0.0,
                         max_edge=max(edges) if edges else 0.0)
    return rows


def build_train(limit=None):
    gt = json.load(open(ANN / "train.json"))
    rows = analyze(gt)
    # Orchard/market scenes are the closest to the product's hard cases; keep them
    # even when the heuristic is borderline.
    priority = {"pear640", "gtekx9"}
    selected = {iid: r for iid, r in rows.items()
                if r["hard"] or r["source"] in priority}
    if limit and len(selected) > limit:
        keep = sorted(selected.values(), key=lambda r: (r["score"], r["max_overlap"]),
                      reverse=True)[:limit]
        selected = {r["file_name"]: r for r in keep}
    names = sorted(r["file_name"] for r in selected.values())
    json.dump(dict(count=len(names), files=names,
                   threshold=dict(overlap_hard=OVERLAP_HARD, overlap_edge=OVERLAP_EDGE,
                                  edge_high=EDGE_HIGH)),
              open(ANN / "hard_train.json", "w"), indent=1)
    (DATA / "hard_train.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"hard train: {len(names)} images / {len(rows)}")
    print("by source", Counter(r["source"] for r in selected.values()))
    print("flags", {k: sum(1 for r in selected.values() if r[k])
                    for k in ("small", "crowded", "border", "low", "occluded")})
    return rows


def build_occluded():
    gt = json.load(open(ANN / "test.json"))
    rows = analyze(gt)
    ids = {iid for iid, r in rows.items() if r["occluded"]}
    view = dict(gt, images=[im for im in gt["images"] if im["id"] in ids],
                annotations=[a for a in gt["annotations"] if a["image_id"] in ids])
    json.dump(view, open(ANN / "occluded.json", "w"), indent=1)
    boxes = len(view["annotations"])
    print(f"occluded test: {len(ids)} images / {boxes} boxes")
    print("by source", Counter(r["source"] for iid, r in rows.items() if iid in ids))
    return view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--no-train", action="store_true")
    p.add_argument("--no-occluded", action="store_true")
    args = p.parse_args()
    if not args.no_train:
        build_train(args.train_limit)
    if not args.no_occluded:
        build_occluded()


if __name__ == "__main__":
    main()
