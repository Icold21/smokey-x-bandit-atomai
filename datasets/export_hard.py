"""Build a fine-tuning dataset with hard training images oversampled.

The base `yolo` export is train/val only. This adds a second copy of the hard
images selected by `datasets/hard_mining.py` (`hard_*.jpg`), so the trainer sees
occluded/small/crowded scenes twice per epoch without touching the holdout.

Usage:
  python datasets/export_hard.py
"""
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
OUT = DATA / "yolo_hard"
NAMES = ["apple", "banana", "orange", "pear"]


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_image(im, anns, split, prefix=""):
    src = DATA / "images" / im["file_name"]
    name = prefix + Path(im["file_name"]).name
    dst = OUT / "images" / split / name
    link(src, dst)
    lbl = OUT / "labels" / split / (dst.stem + ".txt")
    lbl.parent.mkdir(parents=True, exist_ok=True)
    with open(lbl, "w") as f:
        for a in anns:
            x, y, w, h = a["bbox"]
            f.write(f"{a['category_id']} {(x + w / 2) / im['width']:.6f} "
                    f"{(y + h / 2) / im['height']:.6f} "
                    f"{w / im['width']:.6f} {h / im['height']:.6f}\n")
    return name


def main():
    data = json.load(open(DATA / "annotations" / "hard_train.json"))
    hard = set(data["files"])
    for split in ("train", "val"):
        gt = json.load(open(DATA / "annotations" / f"{split}.json"))
        by_img = defaultdict(list)
        for a in gt["annotations"]:
            by_img[a["image_id"]].append(a)
        shutil.rmtree(OUT / "images" / split, ignore_errors=True)
        shutil.rmtree(OUT / "labels" / split, ignore_errors=True)
        base = 0
        dup = 0
        for im in gt["images"]:
            write_image(im, by_img[im["id"]], split)
            base += 1
            if split == "train" and im["file_name"] in hard:
                write_image(im, by_img[im["id"]], split, prefix="hard_")
                dup += 1
        print(split, "base", base, "hard duplicates", dup)

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names: {NAMES}\n", encoding="utf-8")
    print("wrote", OUT / "data.yaml")


if __name__ == "__main__":
    main()
