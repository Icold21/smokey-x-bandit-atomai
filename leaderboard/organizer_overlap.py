"""Audit the organisers' set against the internal benchmark by dHash.

The organiser archive reuses public sources that also appear in our pool, mostly
OpenImages images redistributed through the ``lakshaytyagi01`` Roboflow export.
This script measures that overlap before the external score is quoted. It hashes
the 287 original organiser photos and every internal train/val/dev/test image,
then records the closest match for each organiser photo.

The output is small (only matches within ``--max-dist``) and is committed so the
clean-subset evaluation can be reproduced without re-hashing 21k images.

Usage:
    python leaderboard/organizer_overlap.py --data /path/to/to_test --write
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.build import dhash  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"
SPLITS = ("train", "val", "dev", "test")


def band_index(hashes):
    """16 x 16-bit bands, so a <=8-bit match must share at least one band."""
    index = {}
    for j, h in enumerate(hashes):
        for i in range(16):
            index.setdefault((i, (h >> (16 * i)) & 0xFFFF), []).append(j)
    return index


def closest(h, index, hashes, max_dist):
    best = max_dist + 1
    best_i = -1
    for i in range(16):
        for j in index.get((i, (h >> (16 * i)) & 0xFFFF), ()):
            d = (h ^ hashes[j]).bit_count()
            if d < best:
                best = d
                best_i = j
                if best == 0:
                    return best, best_i
    return best, best_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-dist", type=int, default=8,
                    help="keep the audit at <=8 bits; bands are exact for that range")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data)
    payload = json.load(open(data_dir / "annotations.json", encoding="utf-8"))
    org = [im for im in payload["images"]
           if not Path(im["file_name"]).name.startswith("aug_")]

    bench = []
    for split in SPLITS:
        gt = json.load(open(DATA / "annotations" / f"{split}.json", encoding="utf-8"))
        for im in gt["images"]:
            bench.append((split, im["file_name"],
                          DATA / "images" / im["file_name"]))
    print(f"hashing {len(org)} organiser and {len(bench)} benchmark images", flush=True)
    org_hashes = [dhash(data_dir / im["file_name"]) for im in org]
    bench_hashes = []
    for i, (_, _, path) in enumerate(bench):
        bench_hashes.append(dhash(path))
        if i and i % 4000 == 0:
            print(f"  hashed {i}", flush=True)

    index = band_index(bench_hashes)
    matches, mins = [], []
    for im, h in zip(org, org_hashes):
        dist, j = closest(h, index, bench_hashes, args.max_dist)
        mins.append(dist)
        if 0 <= dist <= args.max_dist:
            split, name, _ = bench[j]
            matches.append(dict(organizer=im["file_name"], distance=dist,
                                split=split, benchmark=name))
    matches.sort(key=lambda m: (m["distance"], m["organizer"]))

    out = dict(
        organizer_images=len(org),
        benchmark_images=len(bench),
        max_distance=args.max_dist,
        at_most_0=sum(d == 0 for d in mins),
        at_most_4=sum(d <= 4 for d in mins),
        at_most_8=sum(d <= 8 for d in mins),
        matches=matches,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "matches"}, indent=1))
    print(f"matches within {args.max_dist}: {len(matches)}")
    if args.write:
        RESULTS.mkdir(exist_ok=True)
        json.dump(out, open(RESULTS / "organizer_overlap.json", "w"),
                  indent=1, ensure_ascii=False)
        print(f"wrote {RESULTS / 'organizer_overlap.json'}")


if __name__ == "__main__":
    main()
