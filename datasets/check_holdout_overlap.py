"""Fail if a fine-tune subset overlaps the frozen holdout.

Checks both exact file names and near-duplicates (dHash <= 8). The holdout is
`data/fruitbench/annotations/test.json`; hard/empty/occluded/mixed/normal views are
subsets of it, so checking test is enough.

Usage:
  python datasets/check_holdout_overlap.py --subset data/finetune_bal8k
  python datasets/check_holdout_overlap.py --subset data/finetune_bal --max-dist 8
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.build import dhash  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
ANN = DATA / "annotations" / "test.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default=str(ROOT / "data" / "finetune_bal8k"))
    p.add_argument("--max-dist", type=int, default=8)
    args = p.parse_args()
    subset = Path(args.subset).resolve()

    test = json.load(open(ANN))
    test_files = [im["file_name"] for im in test["images"]]
    test_pairs = {(Path(f).parent.as_posix(), Path(f).stem) for f in test_files}
    test_stems = {Path(f).stem for f in test_files}

    paths = sorted((subset / "images" / "train").glob("*")) + \
        sorted((subset / "images" / "val").glob("*"))
    if not paths:
        raise SystemExit(f"no images under {subset}")

    name_clash = []
    pair_clash = []
    for path in paths:
        stem = path.stem
        if "__" in stem:
            source, original = stem.split("__", 1)
            pair = (source, original)
        else:
            pair = ("", stem)
        if pair in test_pairs:
            pair_clash.append(path.name)
        if pair[1] in test_stems:
            name_clash.append(path.name)

    test_hashes = [dhash(DATA / "images" / f) for f in tqdm(test_files, desc="test")]
    diffs = []
    for path in tqdm(paths, desc="subset"):
        h = dhash(path)
        best = min((h ^ t).bit_count() for t in test_hashes)
        if best <= args.max_dist:
            diffs.append((path.name, best))

    print(f"subset images: {len(paths)}")
    print(f"exact source+stem clashes: {len(pair_clash)}")
    print(f"duplicate original stems: {len(name_clash)}")
    print(f"dHash <= {args.max_dist}: {len(diffs)}")
    if pair_clash:
        print("clashes:", pair_clash[:10])
    if diffs:
        print("near-duplicates:", diffs[:10])

    if pair_clash or diffs:
        raise SystemExit("HOLDOUT OVERLAP FOUND")
    print("OK: no holdout overlap")


if __name__ == "__main__":
    main()
