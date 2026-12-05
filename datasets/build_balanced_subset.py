"""Build a class-balanced fine-tune subset from `data/finetune`.

The previous subset oversampled pear (58.9% of boxes). This sampler targets a
fixed box budget per class and fills the remaining image slots with empty scenes,
so pear cannot dominate again.

Usage:
  python datasets/build_balanced_subset.py --target 6000 --images 4200 --val 500
  python datasets/build_balanced_subset.py --target 6000 --out data/finetune_bal
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "finetune"
NAMES = ["apple", "banana", "orange", "pear"]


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
                        stem=img.stem, hard=img.stem.startswith("hard_")))
    return out


def balance(records, target, max_images, seed, hard_quota=700, syn_quota=400,
            empty_quota=1200):
    rng = random.Random(seed)
    hard = [r for r in records if "hard_" in r["stem"]]
    synthetic = [r for r in records if r["source"] == "synthetic"]
    empties = [r for r in records if not r["boxes"]]
    rng.shuffle(hard)
    rng.shuffle(synthetic)
    rng.shuffle(empties)
    reserved = hard[:hard_quota] + synthetic[:syn_quota] + empties[:empty_quota]
    reserved_ids = {id(r) for r in reserved}
    empty_ids = {id(r) for r in empties}
    rest = [r for r in records
            if id(r) not in reserved_ids and id(r) not in empty_ids]

    by_class = defaultdict(list)
    for r in rest:
        for c in {b[0] for b in r["boxes"]}:
            by_class[c].append(r)
    for rows in by_class.values():
        rng.shuffle(rows)

    caps = {c: int(target * 1.05) for c in range(4)}
    counts = Counter()
    chosen, used = [], set()
    pointers = {c: 0 for c in range(4)}
    for r in reserved:
        chosen.append(r)
        used.add(r["stem"])
        for b in r["boxes"]:
            counts[b[0]] += 1
    rng.shuffle(chosen)

    def add(r):
        chosen.append(r)
        used.add(r["stem"])
        for b in r["boxes"]:
            counts[b[0]] += 1

    # Fill the least-satisfied class first. Candidate lists are pre-shuffled and
    # each pointer only moves forward, so this stays cheap on 25k records.
    while len(chosen) < max_images:
        deficits = {c: target - counts[c] for c in range(4)}
        if max(deficits.values()) <= 0:
            break
        c = max(range(4), key=lambda k: deficits[k])
        rows = by_class[c]
        advanced = False
        while pointers[c] < len(rows):
            r = rows[pointers[c]]
            pointers[c] += 1
            if r["stem"] in used:
                continue
            new = counts.copy()
            for b in r["boxes"]:
                new[b[0]] += 1
            if any(new[k] > caps[k] for k in range(4)):
                continue
            add(r)
            advanced = True
            break
        if not advanced and all(pointers[k] >= len(by_class[k]) for k in range(4)):
            break

    # Fill any remaining slots with object images that still fit under the caps.
    # Empty scenes are already reserved above, so they cannot crowd out fruit.
    if len(chosen) < max_images:
        rest = [r for r in rest if r["stem"] not in used]
        rng.shuffle(rest)
        for r in rest:
            if len(chosen) >= max_images:
                break
            new = counts.copy()
            for b in r["boxes"]:
                new[b[0]] += 1
            if all(new[k] <= caps[k] for k in range(4)):
                add(r)

    rng.shuffle(chosen)
    return chosen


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
        try:
            dst.hardlink_to(r["img"])
        except OSError:
            shutil.copy2(r["img"], dst)
        shutil.copy2(r["lbl"], lbl_dir / (r["stem"] + ".txt"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=6000,
                   help="target boxes per class")
    p.add_argument("--images", type=int, default=4200)
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--val-target", type=int, default=800,
                   help="target boxes per class in the monitoring val split")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(ROOT / "data" / "finetune_bal"))
    args = p.parse_args()
    out = Path(args.out).resolve()

    train = balance(read_split("train"), args.target, args.images, args.seed)
    val_pool = read_split("val")
    val = balance(val_pool, args.val_target, args.val, args.seed + 1,
                  hard_quota=0, syn_quota=0, empty_quota=50)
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
        boxes = sum(counts.values())
        print(name, "images", len(recs), "boxes", boxes,
              "empty", sum(not r["boxes"] for r in recs),
              "classes", dict(counts),
              "shares", {k: round(v / boxes, 3) for k, v in counts.items()},
              "sources", dict(Counter(r["source"] for r in recs)))


if __name__ == "__main__":
    main()
