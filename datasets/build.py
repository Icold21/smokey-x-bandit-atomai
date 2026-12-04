"""Build a single 4-class detection benchmark from public datasets.

Output (COCO format):
  data/fruitbench/annotations/{train,val,test}.json
  data/fruitbench/annotations/stats.json
  data/fruitbench/manifest.csv
  data/fruitbench/images/<source>/...

Classes: 0 apple, 1 banana, 2 orange, 3 pear.

The test split is meant to be frozen. Fine-tuning uses train/val only.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CATS = [("apple", 0), ("banana", 1), ("orange", 2), ("pear", 3)]
NAME2ID = dict(CATS)
ID2NAME = {v: k for k, v in CATS}
SOURCES = {
    "mbkinaci": "Fruit Images for Object Detection (CC0)",
    "gtekx9": "Fruit Object Detection (MIT)",
    "gtekx9-negative": "Fruit Object Detection, non-target scenes (MIT)",
    "pear640": "Pear640 (CC BY 4.0)",
    "itsmeaman03": "Fruit Detection YOLO (Apache 2.0)",
    "afsananadia": "Fruits Images Dataset: Object Detection (CC0)",
    "lakshaytyagi01": "Fruit Detection Dataset, 6 fruits (CC0)",
    "lvis_fruits": "LVIS Fruits and Vegetables subset (MIT; LVIS images CC BY 4.0)",
    "coco": "COCO val2017 (CC BY 4.0 annotations)",
    "own": "Own photos (hackathon team)",
}


def add(records, path, source, split, group, boxes, allow_empty=False):
    """Append one image record. Empty records are allowed for negative scenes."""
    boxes = [b for b in boxes if b[3] - b[1] >= 2 and b[4] - b[2] >= 2]
    if not boxes and not allow_empty:
        return
    with Image.open(path) as im:
        w, h = im.size
    clean = []
    for cls, x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((max(0, x1), min(w, x2)))
        y1, y2 = sorted((max(0, y1), min(h, y2)))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            clean.append((cls, x1, y1, x2, y2))
    if clean or allow_empty:
        records.append(dict(path=Path(path), source=source, split=split,
                            group=group, width=w, height=h, boxes=clean))


def from_mbkinaci():
    base = RAW / "mbkinaci"
    out = []
    for folder, split in (("train_zip/train", "train"), ("test_zip/test", "test")):
        for xml in (base / folder).glob("*.xml"):
            root = ET.parse(xml).getroot()
            name = root.findtext("filename") or (xml.stem + ".jpg")
            img = base / folder / name
            if not img.exists():
                continue
            boxes = []
            for obj in root.findall("object"):
                cls = NAME2ID.get((obj.findtext("name") or "").lower())
                bb = obj.find("bndbox")
                if cls is None or bb is None:
                    continue
                boxes.append((cls, *[float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]))
            add(out, img, "mbkinaci", split, xml.stem, boxes)
    return out


def from_gtekx9():
    base = RAW / "gtekx9"
    out = []
    for folder, split in (("train", "train"), ("validation", "test"), ("test", "test")):
        ann_file = base / "annotations" / f"{folder}_annotations.json"
        if not ann_file.exists():
            continue
        data = json.load(open(ann_file))
        cats = {c["id"]: c["name"].lower() for c in data["categories"]}
        by_img = defaultdict(list)
        for a in data["annotations"]:
            by_img[a["image_id"]].append(a)
        for rec in data["images"]:
            boxes = []
            for a in by_img[rec["id"]]:
                name = cats.get(a["category_id"])
                if name not in NAME2ID:
                    continue
                x, y, w, h = a["bbox"]
                boxes.append((NAME2ID[name], x, y, x + w, y + h))
            # Keep only images whose labels are a subset of apple/pear. This
            # avoids tangerines/lemons being confused with orange or pear.
            labels = {cats[a["category_id"]] for a in by_img[rec["id"]]}
            if not labels or not labels <= {"apple", "pear"}:
                continue
            img = base / folder / "images" / rec["file_name"]
            if img.exists():
                add(out, img, "gtekx9", split, f"{folder}_{Path(rec['file_name']).stem}", boxes)
    return out


def from_gtekx9_empty(max_images=120, seed=42):
    """Negative scenes: no apple/pear, but often other fruits."""
    base = RAW / "gtekx9"
    out = []
    for folder in ("validation", "test"):
        ann_file = base / "annotations" / f"{folder}_annotations.json"
        if not ann_file.exists():
            continue
        data = json.load(open(ann_file))
        cats = {c["id"]: c["name"].lower() for c in data["categories"]}
        by_img = defaultdict(list)
        for a in data["annotations"]:
            by_img[a["image_id"]].append(a)
        for rec in data["images"]:
            labels = {cats[a["category_id"]] for a in by_img[rec["id"]]}
            if labels & {"apple", "pear"}:
                continue
            img = base / folder / "images" / rec["file_name"]
            if img.exists():
                add(out, img, "gtekx9-negative", "test", f"{folder}_{rec['id']}", [], allow_empty=True)
    random.Random(seed).shuffle(out)
    return out[:max_images]


def _image_index(base):
    return {p.stem: p for p in base.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def _is_test_path(path):
    parts = [p.lower() for p in path.parts]
    return any(p in {"val", "valid", "validation", "test"} or p.startswith("test") for p in parts)


def from_itsmeaman03():
    """Kaggle Fruit Detection YOLO: keep images whose labels are only target classes."""
    base = next((RAW / "itsmeaman03").rglob("labels"), None)
    if base is None:
        return []
    base = base.parent
    images = _image_index(base)
    class_ids = {0: 0, 2: 1, 6: 2}  # apple, banana, orange in the source order
    out = []
    for lbl in base.rglob("*.txt"):
        img = images.get(lbl.stem)
        if img is None:
            continue
        lines = [q for q in lbl.read_text().splitlines() if q.strip()]
        if not lines:
            continue
        ids = [int(q.split()[0]) for q in lines]
        # Other fruits are common in this source. Mixing them in without
        # boxes would create false negatives, so keep pure target scenes.
        if not set(ids) <= set(class_ids):
            continue
        with Image.open(img) as im:
            iw, ih = im.size
        boxes = []
        for q in lines:
            _, x, y, w, h = [float(v) for v in q.split()[:5]]
            boxes.append((class_ids[int(q.split()[0])],
                          (x - w / 2) * iw, (y - h / 2) * ih,
                          (x + w / 2) * iw, (y + h / 2) * ih))
        split = "test" if _is_test_path(lbl) else "train"
        add(out, img, "itsmeaman03", split, lbl.stem, boxes)
    return out


def from_afsananadia():
    """Single-object fruit photos; the file name carries the class."""
    base = RAW / "afsananadia"
    images = _image_index(base)
    class_ids = {"apple": 0, "banana": 1, "orange": 2}
    out = []
    for lbl in base.rglob("*.txt"):
        img = images.get(lbl.stem)
        if img is None:
            continue
        fruit = re.sub(r"[^a-z]", "", lbl.stem.lower())
        cls = class_ids.get(fruit)
        with Image.open(img) as im:
            iw, ih = im.size
        boxes = []
        if cls is not None:
            for q in lbl.read_text().splitlines():
                if not q.strip():
                    continue
                _, x, y, w, h = [float(v) for v in q.split()[:5]]
                boxes.append((cls, (x - w / 2) * iw, (y - h / 2) * ih,
                              (x + w / 2) * iw, (y + h / 2) * ih))
        # Other fruits are valid hard negatives for the four target classes.
        split = "test" if _is_test_path(lbl) else "train"
        add(out, img, "afsananadia", split, lbl.stem, boxes, allow_empty=cls is None)
    return out


def _yolo_boxes(lbl, class_map):
    boxes = []
    for q in lbl.read_text().splitlines():
        if not q.strip():
            continue
        cid, x, y, w, h = q.split()[:5]
        if int(cid) in class_map:
            boxes.append((class_map[int(cid)], float(x), float(y), float(w), float(h)))
    return boxes


def from_lakshaytyagi01():
    """6-class YOLO fruit set; keep target boxes and other-fruit negatives."""
    base = RAW / "lakshaytyagi01" / "Fruits-detection"
    if not base.exists():
        return []
    images = _image_index(base)
    class_map = {0: 0, 1: 1, 3: 2}  # apple, banana, orange
    out = []
    for folder, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        for lbl in (base / folder / "labels").glob("*.txt"):
            img = images.get(lbl.stem)
            if img is None:
                continue
            raw = _yolo_boxes(lbl, class_map)
            ids = [int(q.split()[0]) for q in lbl.read_text().splitlines() if q.strip()]
            if not ids:
                continue
            if set(ids) & set(class_map) and not set(ids) <= set(class_map):
                continue  # mixed target/other: unlabeled fruit would be false negatives
            with Image.open(img) as im:
                iw, ih = im.size
            boxes = [(c, (x - w / 2) * iw, (y - h / 2) * ih,
                      (x + w / 2) * iw, (y + h / 2) * ih)
                     for c, x, y, w, h in raw]
            group = lbl.stem.split(".rf.")[0]
            add(out, img, "lakshaytyagi01", split, group, boxes,
                allow_empty=not boxes)
    return out


def from_lvis_fruits():
    """LVIS fruit/vegetable subset; target classes are apple/banana/orange/pear."""
    base = RAW / "lvis_fruits" / "LVIS_Fruits_And_Vegetables"
    if not base.exists():
        return []
    images = _image_index(base)
    class_map = {1: 0, 6: 1, 44: 2, 48: 3}  # apple, banana, orange, pear
    out = []
    for folder, split in (("train", "train"), ("val", "val"), ("test", "test")):
        for lbl in (base / "labels" / folder).rglob("*.txt"):
            img = images.get(lbl.stem)
            if img is None:
                continue
            ids = [int(q.split()[0]) for q in lbl.read_text().splitlines() if q.strip()]
            if not ids:
                continue
            if set(ids) & set(class_map) and not set(ids) <= set(class_map):
                continue  # mixed target/other
            raw = _yolo_boxes(lbl, class_map)
            with Image.open(img) as im:
                iw, ih = im.size
            boxes = [(c, (x - w / 2) * iw, (y - h / 2) * ih,
                      (x + w / 2) * iw, (y + h / 2) * ih)
                     for c, x, y, w, h in raw]
            add(out, img, "lvis_fruits", split, lbl.stem, boxes,
                allow_empty=not boxes)
    return out


def from_gtekx9_negatives_train():
    """All gtekx9 non-apple/pear scenes as training negatives."""
    base = RAW / "gtekx9"
    out = []
    for folder in ("train", "validation", "test"):
        ann_file = base / "annotations" / f"{folder}_annotations.json"
        if not ann_file.exists():
            continue
        data = json.load(open(ann_file))
        cats = {c["id"]: c["name"].lower() for c in data["categories"]}
        by_img = defaultdict(list)
        for a in data["annotations"]:
            by_img[a["image_id"]].append(a)
        for rec in data["images"]:
            labels = {cats[a["category_id"]] for a in by_img[rec["id"]]}
            if labels & {"apple", "pear"}:
                continue
            img = base / folder / "images" / rec["file_name"]
            if img.exists():
                add(out, img, "gtekx9-negative", "train", f"{folder}_{rec['id']}", [], allow_empty=True)
    return out


def from_pear640(seed=42):
    base = RAW / "pear640"
    images = {p.stem: p for p in (base / "images").glob("*.jpg")}
    labels = {p.stem: p for p in (base / "labels").glob("*.txt")}
    groups = defaultdict(list)
    for stem in images:
        m = re.match(r"^(DSC_\d+)", stem)
        groups[m.group(1) if m else stem].append(stem)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    split_of = {}
    target = {"test": 30, "val": 40}
    taken = set()
    for split in ("test", "val"):
        count = 0
        for g in keys:
            if g in taken:
                continue
            if count >= target[split]:
                break
            for stem in groups[g]:
                split_of[stem] = split
            taken.add(g)
            count += len(groups[g])
    for g in keys:
        if g not in taken:
            for stem in groups[g]:
                split_of[stem] = "train"

    out = []
    for stem, img in images.items():
        lbl = labels.get(stem)
        if not lbl:
            continue
        group = re.match(r"^(DSC_\d+)", stem)
        group = group.group(1) if group else stem
        boxes = []
        for line in open(lbl):
            q = line.split()
            if len(q) < 5:
                continue
            _, x, y, w, h = [float(v) for v in q[:5]]
            with Image.open(img) as im:
                iw, ih = im.size
            boxes.append((3, (x - w / 2) * iw, (y - h / 2) * ih, (x + w / 2) * iw, (y + h / 2) * ih))
        add(out, img, "pear640", split_of[stem], group, boxes)
    return out


def from_coco(max_per_class=120, seed=42):
    base = RAW / "coco"
    ann_file = base / "annotations" / "instances_val2017.json"
    if not ann_file.exists():
        print("COCO not found, skipping")
        return []
    data = json.load(open(ann_file))
    name2id = {c["name"]: c["id"] for c in data["categories"]}
    target = {name: name2id[name] for name in NAME2ID if name in name2id}
    by_class = defaultdict(list)
    by_img = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in target.values():
            by_class[[k for k, v in target.items() if v == a["category_id"]][0]].append(a["image_id"])
            by_img[a["image_id"]].append(a)

    rng = random.Random(seed)
    chosen = set()
    for name in ("apple", "banana", "orange"):
        ids = sorted(set(by_class[name]))
        rng.shuffle(ids)
        chosen.update(ids[:max_per_class])

    images = {r["id"]: r for r in data["images"]}
    out = []
    for iid in sorted(chosen):
        rec = images[iid]
        img = base / "val2017" / rec["file_name"]
        if not img.exists():
            continue
        boxes = []
        for a in by_img[iid]:
            name = next((n for n, cid in target.items() if cid == a["category_id"]), None)
            if name is None or a.get("iscrowd"):
                continue
            x, y, w, h = a["bbox"]
            boxes.append((NAME2ID[name], x, y, x + w, y + h))
        add(out, img, "coco", "test", rec["file_name"], boxes)
    return out


def from_own():
    base = RAW / "own"
    img_dir, lbl_dir = base / "images", base / "labels"
    if not img_dir.exists():
        return []
    out = []
    for img in sorted(img_dir.glob("*")):
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            continue
        with Image.open(img) as im:
            iw, ih = im.size
        boxes = []
        for line in open(lbl):
            q = line.split()
            if len(q) < 5:
                continue
            cls, x, y, w, h = int(q[0]), *[float(v) for v in q[1:5]]
            boxes.append((cls, (x - w / 2) * iw, (y - h / 2) * ih, (x + w / 2) * iw, (y + h / 2) * ih))
        add(out, img, "own", "train", img.stem, boxes)
    return out


def dhash(path, size=16):
    with Image.open(path) as im:
        im.draft("L", (size * 4, size * 4))  # faster JPEG decode; hash is 16x16
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def dedup(records, max_dist=12):
    """Keep the frozen test slice; drop train/val copies of test images instead.

    Public fruit datasets overlap heavily: the same stock photo can appear in
    another source's train split. Dropping the test copy would silently shrink
    the benchmark, so the test image wins and the duplicate in train/val/dev is
    removed.
    """
    hashes = {id(r): dhash(r["path"]) for r in records}
    order = {"mbkinaci": 0, "gtekx9": 1, "pear640": 2, "afsananadia": 3, "itsmeaman03": 4}
    test = sorted([r for r in records if r["split"] == "test"],
                  key=lambda r: (order.get(r["source"], 9), r["group"]))
    rest = [r for r in records if r["split"] != "test"]
    drop, kept = set(), []
    for r in test:
        h = hashes[id(r)]
        if any((h ^ hashes[id(k)]).bit_count() <= max_dist for k in kept):
            drop.add(id(r))
            continue
        for q in rest:
            if id(q) not in drop and (h ^ hashes[id(q)]).bit_count() <= max_dist:
                drop.add(id(q))
        kept.append(r)
    dropped_rest = sum(id(q) in drop for q in rest)
    print(f"dedup: kept {len(kept)}/{len(test)} test images, "
          f"dropped {dropped_rest} train/val copies")
    return [r for r in records if id(r) not in drop]


def split_val_dev(records, val_frac, dev_frac, seed):
    """Carve val/dev by group, not by frame; pear640 keeps its own group split."""
    rng = random.Random(seed)
    pool = [r for r in records if r["split"] == "train" and r["source"] != "pear640"]
    groups = defaultdict(list)
    for r in pool:
        groups[r["group"]].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    total = len(pool)

    def take(n):
        chosen, count = [], 0
        while keys and count < n:
            g = keys.pop()
            chosen += groups[g]
            count += len(groups[g])
        return chosen

    for r in take(int(total * val_frac)):
        r["split"] = "val"
    for r in take(int(total * dev_frac)):
        r["split"] = "dev"
    return records


def is_hard(rec):
    """Heuristic hard-image flag: small, crowded, truncated or low-contrast scenes."""
    if not rec["boxes"]:
        return False
    w, h = rec["width"], rec["height"]
    area = w * h
    small = any((x2 - x1) * (y2 - y1) < 0.02 * area or min(x2 - x1, y2 - y1) < 24
                for _, x1, y1, x2, y2 in rec["boxes"])
    crowded = len(rec["boxes"]) >= 5
    border = any(x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2 for _, x1, y1, x2, y2 in rec["boxes"])
    try:
        arr = np.asarray(Image.open(rec["path"]).convert("L"), dtype=np.float32)
        low = arr.mean() < 70 or arr.std() < 25
    except Exception:
        low = False
    return int(small) + int(crowded) + int(border) + int(low) >= 2


def write_split(records, split, out_dir, next_img_id):
    images, anns, manifest = [], [], []
    for r in records:
        if r["split"] != split:
            continue
        rel = f"{r['source']}/{r['path'].stem}_{hashlib.md5(str(r['path']).encode()).hexdigest()[:6]}{r['path'].suffix.lower()}"
        dst = out_dir / "images" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        try:
            os.link(r["path"], dst)  # hardlink: the benchmark can be 20k+ images
        except OSError:
            shutil.copy2(r["path"], dst)
        iid = next_img_id
        next_img_id += 1
        images.append(dict(id=iid, file_name=rel, width=r["width"], height=r["height"],
                           source=r["source"], group=r["group"],
                           hard=is_hard(r) if split == "test" else False,
                           empty=len(r["boxes"]) == 0))
        counts = Counter()
        for cls, x1, y1, x2, y2 in r["boxes"]:
            counts[ID2NAME[cls]] += 1
            anns.append(dict(id=len(anns) + 1, image_id=iid, category_id=cls,
                             bbox=[round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                             area=round((x2 - x1) * (y2 - y1), 2), iscrowd=0))
        manifest.append(dict(image_id=iid, split=split, source=r["source"], file_name=rel,
                             width=r["width"], height=r["height"], boxes=sum(counts.values()),
                             **{c: counts[c] for c, _ in CATS}))
    payload = dict(
        info=dict(name="FruitBench v1", version="1.0", date=str(date.today()),
                  description="4-class fruit detection benchmark (apple, banana, orange, pear)",
                  sources=SOURCES),
        licenses=[dict(id=i + 1, name=v) for i, v in enumerate(SOURCES.values())],
        categories=[dict(id=i, name=n, supercategory="fruit") for n, i in CATS],
        images=images, annotations=anns,
    )
    path = out_dir / "annotations" / f"{split}.json"
    json.dump(payload, open(path, "w"), indent=1)
    return manifest, next_img_id


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data" / "fruitbench"))
    p.add_argument("--coco-max-per-class", type=int, default=120)
    p.add_argument("--val-frac", type=float, default=0.12)
    p.add_argument("--dev-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-coco", action="store_true")
    p.add_argument("--no-dedup", action="store_true")
    p.add_argument("--dedup-dist", type=int, default=8)
    p.add_argument("--no-own", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    records = from_mbkinaci() + from_gtekx9() + from_pear640(args.seed)
    records += from_gtekx9_empty(seed=args.seed)
    records += from_gtekx9_negatives_train()
    records += from_itsmeaman03() + from_afsananadia()
    records += from_lakshaytyagi01() + from_lvis_fruits()
    if not args.no_coco:
        records += from_coco(args.coco_max_per_class, args.seed)
    if not args.no_own:
        records += from_own()
    records = split_val_dev(records, args.val_frac, args.dev_frac, args.seed)
    if not args.no_dedup:
        records = dedup(records, args.dedup_dist)

    if (out / "images").exists():
        shutil.rmtree(out / "images")
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    manifest, next_id = [], 1
    for split in ("train", "val", "dev", "test"):
        rows, next_id = write_split(records, split, out, next_id)
        manifest += rows

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    stats = {}
    for split in ("train", "val", "dev", "test"):
        sub = [r for r in records if r["split"] == split]
        counts = Counter(ID2NAME[b[0]] for r in sub for b in r["boxes"])
        stats[split] = dict(images=len(sub), boxes=sum(counts.values()),
                            empty_images=sum(not r["boxes"] for r in sub),
                            **{c: counts[c] for c, _ in CATS},
                            sources=dict(Counter(r["source"] for r in sub)))
    json.dump(stats, open(out / "annotations" / "stats.json", "w"), indent=1)

    # Frozen sub-views of the test split. The threshold is still tuned on val.
    test = json.load(open(out / "annotations" / "test.json"))
    for name, key in (("hard", "hard"), ("empty", "empty")):
        imgs = [im for im in test["images"] if im.get(key)]
        ids = {im["id"] for im in imgs}
        view = dict(test, images=imgs,
                    annotations=[a for a in test["annotations"] if a["image_id"] in ids])
        json.dump(view, open(out / "annotations" / f"{name}.json", "w"), indent=1)

    # LVIS validation is extremely banana-heavy (42k banana boxes in train), so a
    # global threshold tuned on all val collapses to a very low confidence. Tune
    # on the rest of val instead; LVIS stays in train/test.
    val = json.load(open(out / "annotations" / "val.json"))
    imgs = [im for im in val["images"] if im.get("source") != "lvis_fruits"]
    ids = {im["id"] for im in imgs}
    tune_view = dict(val, images=imgs,
                     annotations=[a for a in val["annotations"] if a["image_id"] in ids])
    json.dump(tune_view, open(out / "annotations" / "val_tune.json", "w"), indent=1)

    for split, s in stats.items():
        print(f"{split:5s} images={s['images']:4d} boxes={s['boxes']:5d} "
              f"empty={s['empty_images']:3d} "
              + " ".join(f"{c}={s[c]}" for c, _ in CATS))
    print(f"hard={len([im for im in test['images'] if im.get('hard')])} "
          f"empty={len([im for im in test['images'] if im.get('empty')])}")
    print(f"benchmark ready: {out}")


if __name__ == "__main__":
    main()
