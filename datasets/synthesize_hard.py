"""Synthetic hard copies of training images: occlusion, blur, noise, lighting.

The copies keep the original boxes. They are added only to the fine-tuning train
pool; the holdout is untouched.

Usage:
  python datasets/synthesize_hard.py --per-image 1
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
OUT = DATA / "synthetic"


def leaf_occluder(rng, w, h):
    """A textured blob that looks like a leaf/branch in front of the fruit."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(rng.randint(1, 3)):
        cw = rng.randint(max(6, w // 6), max(8, w // 2))
        ch = rng.randint(max(6, h // 6), max(8, h // 2))
        x = rng.randint(0, max(0, w - cw))
        y = rng.randint(0, max(0, h - ch))
        color = (rng.randint(20, 90), rng.randint(60, 150), rng.randint(20, 80),
                 rng.randint(150, 230))
        d.ellipse([x, y, x + cw, y + ch], fill=color)
    return layer


def degrade(im, boxes, seed):
    rng = random.Random(seed)
    im = im.convert("RGB")
    w, h = im.size
    if rng.random() < 0.75 and boxes:
        # Occlude a random part of one or two boxes, not the whole fruit.
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for box in rng.sample(boxes, k=min(len(boxes), rng.randint(1, 2))):
            x, y, bw, bh = [int(v) for v in box]
            x, y = max(0, x), max(0, y)
            bw, bh = max(4, bw), max(4, bh)
            occl = leaf_occluder(rng, bw, bh)
            ox = x + rng.randint(0, max(0, bw // 3))
            oy = y + rng.randint(0, max(0, bh // 3))
            overlay.alpha_composite(occl, (min(ox, w - 1), min(oy, h - 1)))
        im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 2.2)))
    if rng.random() < 0.7:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.55, 1.25))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.65, 1.35))
    if rng.random() < 0.4:
        a = np.asarray(im, dtype=np.float32)
        a += np.random.default_rng(seed).normal(0, rng.uniform(3, 12), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.3:
        # Small cutout, kept away from the entire box.
        d = ImageDraw.Draw(im)
        cw, ch = rng.randint(w // 12, w // 6), rng.randint(h // 12, h // 6)
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        d.rectangle([x, y, x + cw, y + ch], fill=(rng.randint(0, 40),) * 3)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-image", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    hard = json.load(open(DATA / "annotations" / "hard_train.json"))["files"]
    gt = json.load(open(DATA / "annotations" / "train.json"))
    by_name = {im["file_name"]: im for im in gt["images"]}
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    rows = []
    for i, name in enumerate(hard):
        if args.limit and i >= args.limit:
            break
        im_rec = by_name.get(name)
        if not im_rec:
            continue
        src = DATA / "images" / name
        with Image.open(src) as raw:
            raw = raw.convert("RGB")
            boxes = [a["bbox"] for a in by_img.get(im_rec["id"], [])]
            copies = args.per_image + (1 if any(a["category_id"] == 3 for a in by_img.get(im_rec["id"], [])) else 0)
            for k in range(copies):
                seed = int(hashlib.md5(f"{name}_{k}".encode()).hexdigest()[:8], 16)
                out = OUT / f"{Path(name).stem}_syn{k}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                degrade(raw, boxes, seed).save(out, quality=85)
                rows.append(dict(file_name=str(out.relative_to(ROOT)), id=im_rec["id"]))
        if (i + 1) % 250 == 0:
            print(i + 1, "done")
    json.dump(rows, open(DATA / "annotations" / "synthetic_train.json", "w"), indent=1)
    print(f"synthetic hard copies: {len(rows)}")


if __name__ == "__main__":
    main()
