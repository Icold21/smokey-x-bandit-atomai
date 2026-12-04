"""Fill the holdout to per-class quotas by moving images out of train.

This does not drop data and does not re-run models on val/dev/train. It only
moves whole groups from `train` to `test`, so the holdout stays disjoint and the
class support becomes comparable.

Images are already on disk; only the annotation split changes.

Usage:
  python datasets/fill_holdout.py --quota 1200
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.build import ID2NAME, NAME2ID, SOURCES, dhash, is_hard  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
ANN = DATA / "annotations"


def load(split):
    return json.load(open(ANN / f"{split}.json"))


def records_from(gt):
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    out = []
    for im in gt["images"]:
        counts = Counter(a["category_id"] for a in by_img[im["id"]])
        out.append(dict(image=im, anns=by_img[im["id"]],
                        counts=[counts.get(c, 0) for c in range(4)],
                        total=sum(counts.values()),
                        group=(im.get("source", ""), im.get("group", im["id"]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quota", type=int, default=1200,
                   help="minimum instances per class in test")
    p.add_argument("--max-dist", type=int, default=8,
                   help="reject a candidate within this dHash distance of another split")
    args = p.parse_args()

    train, test = load("train"), load("test")
    train_recs = records_from(train)
    test_recs = records_from(test)
    val_recs, dev_recs = records_from(load("val")), records_from(load("dev"))

    # A moved image must not be a near-duplicate of anything left in train/val/dev
    # or of another test image. Rebuild the test on a dHash-safe subset: the first
    # quota pass proved that moving by class alone can pull a copy of a dev image
    # into test (distance 5), which would silently leak.
    print("hashing all images")
    for r in train_recs + val_recs + dev_recs + test_recs:
        r["hash"] = dhash(DATA / "images" / r["image"]["file_name"])

    # 16 bands of 16 bits: if two 256-bit hashes are within 8 bits, at least one
    # band matches exactly, so only matching-band buckets need a full check.
    def bands(h):
        return [(i, (h >> (16 * i)) & 0xFFFF) for i in range(16)]

    index = {}
    for r in train_recs + val_recs + dev_recs + test_recs:
        for key in bands(r["hash"]):
            index.setdefault(key, []).append(r)

    def safe_group(recs):
        for r in recs:
            for key in bands(r["hash"]):
                for other in index.get(key, ()):
                    if other["group"] == r["group"]:
                        continue
                    if (r["hash"] ^ other["hash"]).bit_count() <= args.max_dist:
                        return False
        return True

    test_counts = [sum(r["counts"][c] for r in test_recs) for c in range(4)]
    deficits = [max(0, args.quota - n) for n in test_counts]
    print("test before:", dict(zip([ID2NAME[c] for c in range(4)], test_counts)),
          "deficits:", dict(zip([ID2NAME[c] for c in range(4)], deficits)))

    used_groups = {r["group"] for r in test_recs}
    moved, moved_ids = [], set()
    source_added = Counter()
    next_img = max([im["id"] for s in ("train", "val", "dev", "test")
                    for im in load(s)["images"]]) + 1
    next_ann = max([a["id"] for s in ("train", "val", "dev", "test")
                    for a in load(s)["annotations"]]) + 1

    # Groups keep bursts together. Single-image groups hit quotas cleanly, so they
    # win ties; a large pear640 capture group is only used when nothing else works.
    by_group = defaultdict(list)
    for r in train_recs:
        by_group[r["group"]].append(r)

    unsafe = set()
    for c in range(4):
        while deficits[c] > 0:
            pool = []
            for g, recs in by_group.items():
                if g in used_groups or g in unsafe:
                    continue
                rec = recs[0]
                if not any(r["counts"][c] for r in recs):
                    continue
                boxed = sum(r["counts"][c] for r in recs)
                other = sum(r["total"] for r in recs) - boxed
                pool.append((g, recs, boxed, other))
            if not pool:
                print(f"  ! no candidates left for {ID2NAME[c]}")
                break

            def score(item):
                g, recs, boxed, other = item
                src = recs[0]["image"].get("source", "")
                return (source_added[src], len(recs) > 1, max(0, boxed - deficits[c]),
                        other, boxed, len(recs))

            pool.sort(key=score)
            picked = None
            for item in pool:
                if safe_group(item[1]):
                    picked = item
                    break
                unsafe.add(item[0])
            if picked is None:
                print(f"  ! no dHash-safe candidates left for {ID2NAME[c]}")
                break
            g, recs, boxed, other = picked
            used_groups.add(g)
            for r in recs:
                if r["image"]["id"] in moved_ids:
                    continue
                moved_ids.add(r["image"]["id"])
                moved.append(r)
                source_added[r["image"].get("source", "")] += 1
                for k in range(4):
                    deficits[k] = max(0, deficits[k] - r["counts"][k])
    print("moved:", len(moved), "images", dict(source_added))

    # Drop the moved images from train.
    train = dict(train)
    train["images"] = [im for im in train["images"] if im["id"] not in moved_ids]
    train["annotations"] = [a for a in train["annotations"] if a["image_id"] not in moved_ids]

    # Append them to test with fresh unique ids.
    new_images, new_anns = [], []
    for r in moved:
        im = dict(r["image"])
        old = im["id"]
        im["id"] = next_img
        next_img += 1
        new_images.append(im)
        for a in r["anns"]:
            q = dict(a)
            q["id"] = next_ann
            next_ann += 1
            q["image_id"] = im["id"]
            new_anns.append(q)
    test = dict(test)
    test["images"] = test["images"] + new_images
    test["annotations"] = test["annotations"] + new_anns

    # Recompute hard/empty on the new holdout.
    test_by = defaultdict(list)
    for a in test["annotations"]:
        test_by[a["image_id"]].append(a)
    for im in test["images"]:
        im["hard"] = is_hard(dict(path=DATA / "images" / im["file_name"],
                                  width=im["width"], height=im["height"],
                                  boxes=[(a["category_id"], *[a["bbox"][0], a["bbox"][1],
                                                              a["bbox"][0] + a["bbox"][2],
                                                              a["bbox"][1] + a["bbox"][3]])
                                         for a in test_by[im["id"]]]))
        im["empty"] = not test_by[im["id"]]

    json.dump(train, open(ANN / "train.json", "w"), indent=1)
    json.dump(test, open(ANN / "test.json", "w"), indent=1)
    for name, key in (("hard", "hard"), ("empty", "empty")):
        imgs = [im for im in test["images"] if im.get(key)]
        ids = {im["id"] for im in imgs}
        view = dict(test, images=imgs,
                    annotations=[a for a in test["annotations"] if a["image_id"] in ids])
        json.dump(view, open(ANN / f"{name}.json", "w"), indent=1)

    # stats.json and manifest.csv cover all four splits.
    splits = {s: load(s) for s in ("train", "val", "dev", "test")}
    stats = {}
    rows = []
    for name, gt in splits.items():
        counts = Counter(ID2NAME[a["category_id"]] for a in gt["annotations"])
        stats[name] = dict(
            images=len(gt["images"]), boxes=len(gt["annotations"]),
            empty_images=sum(not any(a["image_id"] == im["id"] for a in gt["annotations"])
                             for im in gt["images"]),
            **{c: counts.get(c, 0) for c in ("apple", "banana", "orange", "pear")},
            sources=dict(Counter(im.get("source", "") for im in gt["images"])),
        )
        by_img = defaultdict(list)
        for a in gt["annotations"]:
            by_img[a["image_id"]].append(a)
        for im in gt["images"]:
            anns = by_img[im["id"]]
            cc = Counter(ID2NAME[a["category_id"]] for a in anns)
            rows.append(dict(image_id=im["id"], split=name, source=im.get("source", ""),
                             file_name=im["file_name"], width=im["width"],
                             height=im["height"], boxes=len(anns),
                             apple=cc.get("apple", 0), banana=cc.get("banana", 0),
                             orange=cc.get("orange", 0), pear=cc.get("pear", 0)))
    json.dump(stats, open(ANN / "stats.json", "w"), indent=1)
    pd.DataFrame(rows).to_csv(DATA / "manifest.csv", index=False)

    test_counts = [sum(1 for a in test["annotations"] if a["category_id"] == c) for c in range(4)]
    print("test after:", dict(zip([ID2NAME[c] for c in range(4)], test_counts)))
    for name, s in stats.items():
        print(name, s["images"], "images", s["boxes"], "boxes",
              {c: s[c] for c in ("apple", "banana", "orange", "pear")})


if __name__ == "__main__":
    main()
