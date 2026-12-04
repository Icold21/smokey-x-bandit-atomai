"""Extra public detection sources used only to expand the fine-tuning train pool.

They never enter the benchmark holdout, so the frozen test and its cached
predictions stay valid.

Sources:
- abrars2 / Fruit Quality Detection (Apache 2.0): apple, banana, orange boxes;
  guava/lime/pomegranate scenes become negatives.
- andrewmvd / Fruit Detection (CC0): banana boxes; other fruits become negatives.
- pfruitlet640 / PFruitlets640 (CC BY 4.0): small, partly hidden pear fruitlets,
  added as hard pear examples.
- james831 / Fruits Dataset (CC BY 4.0): only other fruits, used as hard negatives.
"""
from collections import Counter
from pathlib import Path

from PIL import Image

from datasets.build import RAW, _yolo_boxes, add


def _index_images(base):
    return {p.stem: p for p in base.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def from_abrars2():
    base = RAW / "abrars2" / "Fruit Quality Classification"
    if not base.exists():
        return []
    target = {0: 0, 6: 0, 1: 1, 7: 1, 4: 2, 11: 2}  # apple, banana, orange
    other = {2, 3, 5, 8, 9, 10, 12, 13}
    out = []
    for folder in ("train", "valid"):
        img_root = base / folder / "images"
        images = _index_images(img_root)
        for lbl in (base / folder / "labels").glob("*.txt"):
            img = images.get(lbl.stem)
            if img is None:
                continue
            ids = [int(q.split()[0]) for q in lbl.read_text().splitlines() if q.strip()]
            if not ids:
                continue
            tgt = [i for i in ids if i in target]
            oth = [i for i in ids if i in other]
            if tgt and oth:
                continue  # unlabeled other fruit would be a false negative risk
            raw = _yolo_boxes(lbl, target)
            with Image.open(img) as im:
                iw, ih = im.size
            boxes = [(c, (x - w / 2) * iw, (y - h / 2) * ih,
                      (x + w / 2) * iw, (y + h / 2) * ih)
                     for c, x, y, w, h in raw]
            add(out, img, "abrars2", "train", f"{folder}_{lbl.stem}", boxes,
                allow_empty=not boxes)
    return out


def from_andrewmvd():
    import xml.etree.ElementTree as ET

    base = RAW / "andrewmvd"
    if not base.exists():
        return []
    images = _index_images(base / "images")
    out = []
    for xml in (base / "annotations").glob("*.xml"):
        root = ET.parse(xml).getroot()
        name = root.findtext("filename") or (xml.stem + ".jpg")
        img = images.get(Path(name).stem)
        if img is None:
            continue
        boxes = []
        for obj in root.findall("object"):
            if (obj.findtext("name") or "").lower() != "banana":
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            boxes.append((1, *[float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]))
        add(out, img, "andrewmvd", "train", xml.stem, boxes, allow_empty=not boxes)
    return out


def from_pfruitlet640():
    base = RAW / "pfruitlet640" / "PFruitlets640"
    if not base.exists():
        return []
    images = _index_images(base / "images")
    out = []
    import re
    for lbl in (base / "labels").glob("*.txt"):
        qs = [q for q in lbl.read_text().splitlines() if q.strip()]
        if not qs or not qs[0].split()[0].isdigit():
            continue
        img = images.get(lbl.stem)
        if img is None:
            continue
        with Image.open(img) as im:
            iw, ih = im.size
        boxes = []
        for q in qs:
            _, x, y, w, h = [float(v) for v in q.split()[:5]]
            boxes.append((3, (x - w / 2) * iw, (y - h / 2) * ih,
                          (x + w / 2) * iw, (y + h / 2) * ih))
        group = re.sub(r"_\d+$", "", lbl.stem)
        add(out, img, "pfruitlet640", "train", group, boxes)
    return out


def from_james831(limit=1500, seed=0):
    """Other-fruit scenes only: hard negatives for the four target classes."""
    import random

    base = RAW / "james831"
    if not base.exists():
        return []
    out = []
    for folder in ("train", "valid"):
        img_root = base / folder / "images"
        images = _index_images(img_root)
        for img in images.values():
            add(out, img, "james831", "train", f"{folder}_{img.stem}", [],
                allow_empty=True)
    random.Random(seed).shuffle(out)
    return out[:limit]


def from_coco_extra(max_per_class=1000):
    """COCO val2017 apple/banana/orange boxes, used only for fine-tuning."""
    from datasets.build import from_coco

    ann = RAW / "coco" / "annotations" / "instances_val2017.json"
    if not ann.exists() or not (RAW / "coco" / "val2017").exists():
        return []
    recs = from_coco(max_per_class=max_per_class)
    for r in recs:
        r["split"] = "train"
        r["source"] = "coco"
    return recs


def build_extra():
    records = (from_abrars2() + from_andrewmvd() + from_pfruitlet640()
               + from_james831() + from_coco_extra())
    counts = Counter()
    for r in records:
        for b in r["boxes"]:
            counts[b[0]] += 1
    print("extra records", len(records), "boxes", dict(counts),
          "empty", sum(not r["boxes"] for r in records))
    return records


if __name__ == "__main__":
    build_extra()
