"""Build the normal and mixed holdout views from the frozen test split.

Both views are report-only subsets of `test.json`; no image is added or removed
from the main holdout.

- `normal.json`: exactly one target class, and not in hard/empty/occluded;
- `mixed.json`: at least two target classes in the same image.

Usage:
  python datasets/build_views.py
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "fruitbench" / "annotations"


def load(name):
    return json.load(open(ANN / f"{name}.json"))


def subset(gt, ids, note):
    view = dict(gt)
    view["images"] = [im for im in gt["images"] if im["id"] in ids]
    view["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]
    view.setdefault("info", {})["view"] = note
    return view


def main():
    test = load("test")
    cats = {c["id"]: c["name"] for c in test["categories"]}
    by_image = defaultdict(set)
    boxes = Counter()
    for a in test["annotations"]:
        by_image[a["image_id"]].add(cats[a["category_id"]])
        boxes[a["image_id"]] += 1

    hard = {im["id"] for im in load("hard")["images"]}
    empty = {im["id"] for im in load("empty")["images"]}
    occluded = {im["id"] for im in load("occluded")["images"]}

    mixed_ids = {iid for iid, names in by_image.items() if len(names) >= 2}
    normal_ids = {iid for iid, names in by_image.items() if len(names) == 1}
    normal_ids -= hard | empty | occluded

    for name, ids, note in (
        ("normal", normal_ids, "single-class, non-hard, non-empty, non-occluded"),
        ("mixed", mixed_ids, "two or more target classes in one image"),
    ):
        view = subset(test, ids, note)
        json.dump(view, open(ANN / f"{name}.json", "w"), indent=1)
        used = Counter(cats[a["category_id"]] for a in view["annotations"])
        sources = Counter(im.get("source", "") for im in view["images"])
        print(f"{name}: {len(view['images'])} images / "
              f"{len(view['annotations'])} boxes")
        print("  classes", dict(sorted(used.items())))
        print("  sources", dict(sorted(sources.items())))


if __name__ == "__main__":
    main()
