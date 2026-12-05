"""Class-aware subset of `data/finetune` for a time-boxed overnight fine-tune.

The full pool is 25k images, which is several hours per epoch on the 6 GB local
GPU. This sampler keeps the hard/pear-heavy part but bounds the image count and
the banana/orange imbalance, so a few epochs fit before morning.

Usage:
  python datasets/build_finetune_subset.py --images 4800 --val 600
  python datasets/build_finetune_subset.py --images 300 --val 80 --out data/calib
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "finetune"
NAMES = ["apple", "banana", "orange", "pear"]

# Source quotas. Rare classes and hard views get the large shares; banana-heavy
# LVIS gets a small one because banana is the easy class.
QUOTA = {
    "pear640": 380,
    "pfruitlet640": 480,
    "gtekx9": 520,
    "lakshaytyagi01": 620,
    "lvis_fruits": 620,
    "abrars2": 460,
    "andrewmvd": 130,
    "mbkinaci": 120,
    "itsmeaman03": 95,
    "afsananadia": 95,
    "james831": 260,
    "gtekx9-negative": 160,
    "synthetic": 420,
}


def read_split(split):
    images = SRC / "images" / split
    labels = SRC / "labels" / split
    out = []
    for img in sorted(images.glob("*")):
        lbl = labels / (img.stem + ".txt")
        if not lbl.exists():
            continue
        source = img.stem.split("__", 1)[0]
        boxes = []
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                boxes.append((int(parts[0]), *[float(v) for v in parts[1:]]))
        out.append(dict(img=img, lbl=lbl, source=source, boxes=boxes,
                        stem=img.stem))
    return out


def sample(records, limit, seed, hard_boost=True):
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for r in records:
        by_source[r["source"]].append(r)
    for rows in by_source.values():
        rng.shuffle(rows)
        if hard_boost:
            rows.sort(key=lambda r: (not r["stem"].startswith("hard_"),
                                     not any(b[0] == 3 for b in r["boxes"])))

    chosen, seen = [], set()
    # First pass: quotas per source.
    for source, quota in QUOTA.items():
        for r in by_source.get(source, [])[:quota]:
            chosen.append(r)
            seen.add(r["stem"])
    # Fill the rest round-robin so every source still appears.
    pools = [list(v) for v in by_source.values()]
    for pool in pools:
        rng.shuffle(pool)
    i = 0
    while len(chosen) < limit and any(pools):
        pool = pools[i % len(pools)]
        if pool:
            r = pool.pop()
            if r["stem"] not in seen:
                chosen.append(r)
                seen.add(r["stem"])
        i += 1
    rng.shuffle(chosen)
    return chosen[:limit]


def write(records, split, out):
    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    if img_dir.exists():
        shutil.rmtree(img_dir)
    if lbl_dir.exists():
        shutil.rmtree(lbl_dir)
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for r in records:
        dst = img_dir / r["img"].name
        if dst.exists():
            dst.unlink()
        try:
            dst.hardlink_to(r["img"])
        except OSError:
            shutil.copy2(r["img"], dst)
        shutil.copy2(r["lbl"], lbl_dir / (r["stem"] + ".txt"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=int, default=4800)
    p.add_argument("--val", type=int, default=600)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(ROOT / "data" / "finetune_sub"))
    args = p.parse_args()
    out = Path(args.out).resolve()

    train = sample(read_split("train"), args.images, args.seed)
    val = sample(read_split("val"), args.val, args.seed + 1, hard_boost=False)
    write(train, "train", out)
    write(val, "val", out)
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names: {NAMES}\n", encoding="utf-8")

    for name, recs in (("train", train), ("val", val)):
        counts = Counter()
        for r in recs:
            for b in r["boxes"]:
                counts[NAMES[b[0]]] += 1
        print(name, "images", len(recs), "boxes", dict(counts),
              "empty", sum(not r["boxes"] for r in recs),
              "sources", dict(Counter(r["source"] for r in recs)))


if __name__ == "__main__":
    main()
