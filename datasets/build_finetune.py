"""Build the expanded fine-tuning dataset (train only changes).

Base train comes from the benchmark, extra public detection sources are appended,
and hard images are duplicated plus synthetic degraded copies. The benchmark
holdout/val and their annotations are untouched.

Usage:
  python datasets/build_finetune.py
"""
import argparse
import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
OUT = ROOT / "data" / "finetune"
NAMES = ["apple", "banana", "orange", "pear"]


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def records_from_coco(split):
    gt = json.load(open(DATA / "annotations" / f"{split}.json"))
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    out = []
    for im in gt["images"]:
        out.append(dict(path=DATA / "images" / im["file_name"],
                        file_name=im["file_name"], width=im["width"],
                        height=im["height"], source=im.get("source", ""),
                        group=(im.get("source", ""), im.get("group", im["id"])),
                        boxes=[(a["category_id"], *a["bbox"]) for a in by_img[im["id"]]]))
    return out


def add_extra(records):
    import sys
    sys.path.insert(0, str(ROOT))
    from datasets.extra_train import build_extra

    for r in build_extra():
        records.append(dict(path=r["path"], file_name=str(r["path"]), width=r["width"],
                            height=r["height"], source=r["source"], group=r["group"],
                            boxes=r["boxes"]))
    return records


def add_hard(records):
    hard = set(json.load(open(DATA / "annotations" / "hard_train.json"))["files"])
    base = [r for r in records if r["file_name"] in hard]
    return base


def add_synthetic(records):
    meta = json.load(open(DATA / "annotations" / "synthetic_train.json"))
    by_id = {}
    for r in records:
        key = Path(r["file_name"]).name
        by_id[key] = r
    train_gt = json.load(open(DATA / "annotations" / "train.json"))
    by_img = defaultdict(list)
    for a in train_gt["annotations"]:
        by_img[a["image_id"]].append(a)
    out = []
    for row in meta:
        src = ROOT / row["file_name"]
        anns = by_img.get(row["id"], [])
        if not src.exists():
            continue
        out.append(dict(path=src, file_name=row["file_name"], width=None, height=None,
                        source="synthetic", group=("synthetic", row["file_name"]),
                        boxes=[(a["category_id"], *a["bbox"]) for a in anns]))
    return out


def filter_against_holdout(records, max_dist=8):
    """Drop any fine-tune image that is a near-duplicate of a holdout image."""
    import sys
    sys.path.insert(0, str(ROOT))
    from datasets.build import dhash

    test = json.load(open(DATA / "annotations" / "test.json"))
    test_hashes = [dhash(DATA / "images" / im["file_name"]) for im in test["images"]]
    # 16 x 16-bit bands: a <=8-bit match must share at least one band.
    index = {}
    for h in test_hashes:
        for i in range(16):
            index.setdefault((i, (h >> (16 * i)) & 0xFFFF), []).append(h)

    def close(h):
        for i in range(16):
            for other in index.get((i, (h >> (16 * i)) & 0xFFFF), ()):
                if (h ^ other).bit_count() <= max_dist:
                    return True
        return False

    kept, dropped = [], 0
    for r in records:
        try:
            if close(dhash(r["path"])):
                dropped += 1
                continue
        except Exception:
            pass
        kept.append(r)
    print(f"holdout dedup: dropped {dropped} fine-tune images")
    return kept


def cap_banana(records, cap):
    counts = Counter()
    for r in records:
        for b in r["boxes"]:
            counts[b[0]] += 1
    over = counts[1] - cap
    if over <= 0:
        return records
    drop = set()
    best = sorted([r for r in records if any(b[0] == 1 for b in r["boxes"])],
                  key=lambda r: sum(1 for b in r["boxes"] if b[0] == 1) -
                  sum(1 for b in r["boxes"] if b[0] == 3), reverse=True)
    for r in best:
        if over <= 0:
            break
        if any(b[0] == 3 for b in r["boxes"]):
            continue
        n = sum(1 for b in r["boxes"] if b[0] == 1)
        drop.add(id(r))
        over -= n
    print(f"banana cap: dropped {len(drop)} images, {counts[1] - max(over, 0)} -> {max(over, 0)}")
    return [r for r in records if id(r) not in drop]


def write_split(name, records):
    img_dir = OUT / "images" / name
    lbl_dir = OUT / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for r in records:
        stem = Path(r["file_name"]).stem
        src = Path(r["path"])
        if r["width"] is None:
            from PIL import Image
            with Image.open(src) as im:
                r["width"], r["height"] = im.size
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)
        dst = img_dir / f"{r['source'].replace('/', '_')}__{safe}{src.suffix.lower()}"
        link(src, dst)
        with open(lbl_dir / (dst.stem + ".txt"), "w") as f:
            for cid, x, y, w, h in r["boxes"]:
                f.write(f"{cid} {(x + w / 2) / r['width']:.6f} "
                        f"{(y + h / 2) / r['height']:.6f} "
                        f"{w / r['width']:.6f} {h / r['height']:.6f}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--banana-cap", type=int, default=22000)
    p.add_argument("--no-synthetic", action="store_true")
    args = p.parse_args()

    train = records_from_coco("train")
    val = records_from_coco("val")
    base_train = list(train)
    hard_records = add_hard(base_train)
    train = add_extra(train)
    if not args.no_synthetic:
        train += add_synthetic(train)
    # Hard originals are duplicated, not replaced.
    for r in hard_records:
        q = dict(r)
        q["file_name"] = "hard_" + Path(r["file_name"]).name
        train.append(q)
    train = filter_against_holdout(train)
    train = cap_banana(train, args.banana_cap)

    if OUT.exists():
        for sub in ("images", "labels"):
            shutil.rmtree(OUT / sub, ignore_errors=True)
    write_split("train", train)
    write_split("val", val)
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names: {NAMES}\n", encoding="utf-8")

    for name, recs in (("train", train), ("val", val)):
        counts = Counter()
        for r in recs:
            for b in r["boxes"]:
                counts[b[0]] += 1
        by_src = Counter(r["source"] for r in recs)
        print(name, "images", len(recs), "boxes", dict((NAMES[k], v) for k, v in counts.items()),
              "empty", sum(not r["boxes"] for r in recs))
        print("  sources", dict(by_src))


if __name__ == "__main__":
    main()
