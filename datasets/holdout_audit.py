"""Audit the holdout: prove `test` is not used for training or tuning.

Checks, in order:

1. `test` file names do not appear in `train`/`val`/`dev`;
2. `(source, group)` keys do not overlap, so a burst/capture group cannot sit on
   both sides;
3. every test image is at least 9 bits away from every other split in 256-bit
   dHash space (the build drops train/val/dev copies at distance <= 8);
4. `hard`/`empty` are sub-views of `test`;
5. `val_tune` is a sub-view of `val`.

Writes `data/fruitbench/annotations/holdout_audit.json`.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.build import dhash  # noqa: E402

DATA = ROOT / "data" / "fruitbench"


def load(split):
    return json.load(open(DATA / "annotations" / f"{split}.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--examples", type=int, default=10)
    p.add_argument("--no-hash", action="store_true", help="skip the perceptual check")
    args = p.parse_args()

    splits = {s: load(s) for s in ("train", "val", "dev", "test")}
    test = splits["test"]
    rest = {s: splits[s] for s in ("train", "val", "dev")}

    test_names = {im["file_name"] for im in test["images"]}
    name_hits = {s: sorted(test_names & {im["file_name"] for im in gt["images"]})
                 for s, gt in rest.items()}
    test_groups = {(im.get("source", ""), im.get("group")) for im in test["images"]}
    group_hits = {s: sorted(test_groups & {(im.get("source", ""), im.get("group"))
                                           for im in gt["images"]})
                  for s, gt in rest.items()}

    hard = load("hard")
    empty = load("empty")
    test_ids = {im["id"] for im in test["images"]}
    val = splits["val"]
    val_ids = {im["id"] for im in val["images"]}
    val_tune = load("val_tune")

    audit = dict(
        test_images=len(test["images"]),
        test_boxes=len(test["annotations"]),
        test_categories={c["name"]: sum(1 for a in test["annotations"]
                                        if a["category_id"] == c["id"])
                         for c in test["categories"]},
        file_name_overlap={s: len(v) for s, v in name_hits.items()},
        group_overlap={s: len(v) for s, v in group_hits.items()},
        hard_is_subset=all(im["id"] in test_ids for im in hard["images"]),
        empty_is_subset=all(im["id"] in test_ids for im in empty["images"]),
        hard_images=len(hard["images"]),
        empty_images=len(empty["images"]),
        val_tune_is_subset=all(im["id"] in val_ids for im in val_tune["images"]),
        val_tune_images=len(val_tune["images"]),
    )

    if not args.no_hash:
        test_paths = [(im["file_name"], DATA / "images" / im["file_name"])
                      for im in test["images"]]
        rest_paths = [(s, im["file_name"], DATA / "images" / im["file_name"])
                      for s, gt in rest.items() for im in gt["images"]]
        print(f"hashing {len(test_paths)} test and {len(rest_paths)} other images")
        test_hashes = [dhash(p) for _, p in test_paths]
        rest_hashes = [dhash(p) for _, _, p in rest_paths]
        mins, examples = [], []
        for (name, _), h in zip(test_paths, test_hashes):
            best, best_i = 10 ** 9, -1
            for i, rh in enumerate(rest_hashes):
                d = (h ^ rh).bit_count()
                if d < best:
                    best, best_i = d, i
                    if best == 0:
                        break
            mins.append(best)
            examples.append((best, name, rest_paths[best_i][0], rest_paths[best_i][1]))
        examples.sort()
        audit["hash"] = dict(
            compared=len(test_hashes) * len(rest_hashes),
            min_distance=min(mins) if mins else None,
            at_most_8=sum(d <= 8 for d in mins),
            at_most_12=sum(d <= 12 for d in mins),
            at_most_16=sum(d <= 16 for d in mins),
            at_most_24=sum(d <= 24 for d in mins),
            closest=[dict(distance=d, test=a, split=b, other=c)
                     for d, a, b, c in examples[:args.examples]],
        )

    json.dump(audit, open(DATA / "annotations" / "holdout_audit.json", "w"), indent=1)
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
