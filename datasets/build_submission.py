"""Build the 200-photo submission set from the internal train pool.

The organisers require a 200-photo set with a 150/50 train/val split, at least 30
empty training frames and 10 empty validation frames, at least 40 instances of
each class in train and 15 in validation, and no group leaking across the split.

We draw only from the internal `train` split. That keeps the internal `val`,
`dev` and `test` unseen by the fine-tuned model, so its threshold stays honest.
Images are hardlinked, not copied.

Output:
  data/submission/images/{train,val}
  data/submission/labels/{train,val}
  data/submission/data.yaml
  data/submission/manifest.csv
  data/submission/stats.json
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
OUT = ROOT / "data" / "submission"
NAMES = ["apple", "banana", "orange", "pear"]
LICENCE = {
    "mbkinaci": "CC0",
    "gtekx9": "MIT",
    "gtekx9-negative": "MIT",
    "pear640": "CC BY 4.0",
    "itsmeaman03": "Apache 2.0",
    "afsananadia": "CC0",
    "lakshaytyagi01": "CC0",
    "lvis_fruits": "MIT annotations; LVIS images CC BY 4.0",
    "coco": "CC BY 4.0",
    "own": "team-owned",
}


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_train_pool():
    gt = json.load(open(DATA / "annotations" / "train.json"))
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    rows = []
    for im in gt["images"]:
        counts = [0, 0, 0, 0]
        for a in by_img[im["id"]]:
            counts[a["category_id"]] += 1
        rows.append(dict(file_name=im["file_name"], id=im["id"], width=im["width"],
                         height=im["height"], source=im.get("source", ""),
                         group=(im.get("source", ""), im.get("group", im["id"])),
                         boxes=by_img[im["id"]], counts=counts,
                         total=sum(counts)))
    return rows


def greedy(image_pool, used_groups, n_images, quotas, rng):
    """Pick small scenes that cover the scarce classes, then diverse filler.

    Preferring small scenes avoids one LVIS frame with 200 bananas swallowing the
    whole set: the submission should look like 200 ordinary photos, not a dump of
    the densest images.
    """
    pool = [r for r in image_pool if r["group"] not in used_groups]
    rng.shuffle(pool)
    chosen = []
    have = [0, 0, 0, 0]
    while len(chosen) < n_images and pool:
        deficit = [max(0, quotas[c] - have[c]) for c in range(4)]
        need = [c for c in range(4) if deficit[c] > 0]
        pick = None
        if need:
            options = [r for r in pool if any(r["counts"][c] for c in need)]
            if options:
                pick = max(options, key=lambda r: (sum(1 for c in need if r["counts"][c]),
                                                   -r["total"]))
        if pick is None:
            used_src = defaultdict(int)
            for r in chosen:
                used_src[r["source"]] += 1
            pick = min(pool, key=lambda r: (used_src[r["source"]], r["total"]))
        pool.remove(pick)
        chosen.append(pick)
        used_groups.add(pick["group"])
        have = [have[c] + pick["counts"][c] for c in range(4)]
    return chosen, have


def pick_empty(empty_pool, used_groups, n, rng):
    pool = [r for r in empty_pool if r["group"] not in used_groups]
    rng.shuffle(pool)
    # Round-robin by source so one dataset does not dominate the negatives.
    by_source = defaultdict(list)
    for r in pool:
        by_source[r["source"]].append(r)
    order = sorted(by_source)
    chosen = []
    while len(chosen) < n and any(by_source[s] for s in order):
        for s in order:
            if by_source[s] and len(chosen) < n:
                r = by_source[s].pop()
                chosen.append(r)
                used_groups.add(r["group"])
    return chosen


def write_split(name, rows):
    img_dir = OUT / "images" / name
    lbl_dir = OUT / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for r in rows:
        src = DATA / "images" / r["file_name"]
        dst = img_dir / Path(r["file_name"]).name
        link(src, dst)
        with open(lbl_dir / (dst.stem + ".txt"), "w") as f:
            for a in r["boxes"]:
                x, y, w, h = a["bbox"]
                f.write(f"{a['category_id']} {(x + w / 2) / r['width']:.6f} "
                        f"{(y + h / 2) / r['height']:.6f} "
                        f"{w / r['width']:.6f} {h / r['height']:.6f}\n")
        manifest.append(dict(split=name, file=dst.name, source=r["source"],
                             licence=LICENCE.get(r["source"], ""),
                             group=r["group"][1], boxes=r["total"],
                             apple=r["counts"][0], banana=r["counts"][1],
                             orange=r["counts"][2], pear=r["counts"][3]))
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-images", type=int, default=150)
    p.add_argument("--val-images", type=int, default=50)
    p.add_argument("--train-empty", type=int, default=30)
    p.add_argument("--val-empty", type=int, default=10)
    p.add_argument("--train-per-class", type=int, default=40)
    p.add_argument("--val-per-class", type=int, default=15)
    args = p.parse_args()

    rng = random.Random(args.seed)
    pool = load_train_pool()
    target = [r for r in pool if r["total"] > 0]
    empty = [r for r in pool if r["total"] == 0]
    print(f"train pool: {len(target)} target, {len(empty)} empty")

    used = set()
    val_target_n = args.val_images - args.val_empty
    train_target_n = args.train_images - args.train_empty
    qv = [args.val_per_class] * 4
    qt = [args.train_per_class] * 4

    val_target, val_counts = greedy(target, used, val_target_n, qv, rng)
    train_target, train_counts = greedy(target, used, train_target_n, qt, rng)
    val_empty = pick_empty(empty, used, args.val_empty, rng)
    train_empty = pick_empty(empty, used, args.train_empty, rng)

    for label, rows, counts in (("train", train_target + train_empty, train_counts),
                                ("val", val_target + val_empty, val_counts)):
        have = [sum(r["counts"][c] for r in rows) for c in range(4)]
        print(f"{label}: {len(rows)} images, {sum(r['total'] for r in rows)} boxes, "
              f"empty={sum(1 for r in rows if r['total'] == 0)}, "
              f"classes={dict(zip(NAMES, have))}")

    if OUT.exists():
        for sub in ("images", "labels"):
            shutil.rmtree(OUT / sub, ignore_errors=True)
    manifest = write_split("train", train_target + train_empty)
    manifest += write_split("val", val_target + val_empty)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names: {NAMES}\n", encoding="utf-8")

    stats = {}
    for split in ("train", "val"):
        rows = [r for r in manifest if r["split"] == split]
        stats[split] = dict(
            images=len(rows), empty=sum(1 for r in rows if r["boxes"] == 0),
            boxes=sum(r["boxes"] for r in rows),
            classes={n: sum(r[n] for r in rows) for n in NAMES},
            sources={s: sum(1 for r in rows if r["source"] == s)
                     for s in sorted({r["source"] for r in rows})},
            groups=len({r["group"] for r in rows}),
        )
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
