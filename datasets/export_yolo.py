"""Export the COCO benchmark to YOLO format for fine-tuning.

Only `train`/`val` are exported. `test` is the holdout and is deliberately absent
from the YOLO tree, so a training run physically cannot read it. `dev` is also
excluded because it is reserved for ensemble weights.
"""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
OUT = DATA / "yolo"
NAMES = ["apple", "banana", "orange", "pear"]


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    # Remove any stale test export from an older build.
    for sub in ("images", "labels"):
        shutil.rmtree(OUT / sub / "test", ignore_errors=True)

    for split in ("train", "val"):
        gt = json.load(open(DATA / "annotations" / f"{split}.json"))
        by_img = {}
        for a in gt["annotations"]:
            x, y, w, h = a["bbox"]
            by_img.setdefault(a["image_id"], []).append((a["category_id"], x, y, w, h))
        for im in gt["images"]:
            src = DATA / "images" / im["file_name"]
            dst = OUT / "images" / split / Path(im["file_name"]).name
            link(src, dst)
            lbl = OUT / "labels" / split / (dst.stem + ".txt")
            lbl.parent.mkdir(parents=True, exist_ok=True)
            with open(lbl, "w") as f:
                for cid, x, y, w, h in by_img.get(im["id"], []):
                    f.write(f"{cid} {(x + w / 2) / im['width']:.6f} "
                            f"{(y + h / 2) / im['height']:.6f} "
                            f"{w / im['width']:.6f} {h / im['height']:.6f}\n")
        print(split, len(gt["images"]), "images")
    yaml = OUT / "data.yaml"
    yaml.write_text(
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names: {NAMES}\n",
        encoding="utf-8",
    )
    print("wrote", yaml)


if __name__ == "__main__":
    main()
