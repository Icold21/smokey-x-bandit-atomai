"""Dataset QA helpers: statistics and annotated contact sheets."""
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
COLORS = {"apple": "#e63946", "banana": "#f4a261", "orange": "#fb8500", "pear": "#2a9d8f"}


def load(split):
    return json.load(open(DATA / "annotations" / f"{split}.json"))


def stats():
    return pd.DataFrame(json.load(open(DATA / "annotations" / "stats.json"))).T


def grid(split="test", n=12, seed=0, size=320, out=None):
    data = load(split)
    cats = {c["id"]: c["name"] for c in data["categories"]}
    by_img = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    images = data["images"][:]
    random.Random(seed).shuffle(images)
    images = images[:n]
    cols = 4
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * size, rows * size), "white")
    for i, rec in enumerate(images):
        im = Image.open(DATA / "images" / rec["file_name"]).convert("RGB")
        d = ImageDraw.Draw(im)
        for a in by_img.get(rec["id"], []):
            x, y, w, h = a["bbox"]
            name = cats[a["category_id"]]
            d.rectangle([x, y, x + w, y + h], outline=COLORS[name], width=3)
            d.text((x + 3, y + 2), name, fill="white")
        d.text((4, 4), rec.get("source", ""), fill="yellow")
        im.thumbnail((size, size))
        canvas.paste(im, ((i % cols) * size, (i // cols) * size))
    if out:
        canvas.save(out)
    return canvas


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--out", default=str(ROOT / "data" / "qa" / "grid.jpg"))
    args = p.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    grid(args.split, args.n, out=args.out)
    print(args.out)
