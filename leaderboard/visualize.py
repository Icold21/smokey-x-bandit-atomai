"""Small plotting helpers for the leaderboard notebook."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"
COLORS = {"apple": "#e63946", "banana": "#f4a261", "orange": "#fb8500", "pear": "#2a9d8f"}


def bars(df):
    ax = df.set_index("model")[["mAP50_3", "mAP50_4"]].plot.bar(figsize=(10, 4), rot=20)
    ax.set_ylabel("mAP50")
    ax.set_title("Common 3 classes vs all 4 classes (zero-shot)")
    ax.grid(axis="y", alpha=0.3)
    return ax


def per_class(df, metric="f1"):
    rows = {}
    for name in df.model:
        path = RESULTS / f"{name}.json"
        if path.exists():
            rows[name] = {c: v[metric] for c, v in json.load(open(path))["per_class"].items()}
    table = pd.DataFrame(rows).T
    ax = table.plot.bar(figsize=(10, 4), rot=20)
    ax.set_ylabel(metric)
    ax.set_title(f"Per-class {metric} at the tuned threshold")
    ax.grid(axis="y", alpha=0.3)
    return table, ax


def predictions(model, split="test", n=8, size=320, seed=0):
    gt = json.load(open(DATA / "annotations" / f"{split}.json"))
    preds = json.load(open(RESULTS / "preds" / f"{model}_{split}.json"))
    cats = {c["id"]: c["name"] for c in gt["categories"]}
    by_img = {}
    for p in preds:
        by_img.setdefault(p["image_id"], []).append(p)
    images = gt["images"][:n]
    cols, rows = 4, (len(images) + 3) // 4
    canvas = Image.new("RGB", (cols * size, rows * size), "white")
    for i, rec in enumerate(images):
        im = Image.open(DATA / "images" / rec["file_name"]).convert("RGB")
        d = ImageDraw.Draw(im)
        for p in sorted(by_img.get(rec["id"], []), key=lambda x: x["score"], reverse=True)[:20]:
            x, y, w, h = p["bbox"]
            name = cats[p["category_id"]]
            d.rectangle([x, y, x + w, y + h], outline=COLORS[name], width=3)
            d.text((x + 2, y + 1), f"{name} {p['score']:.2f}", fill="white")
        im.thumbnail((size, size))
        canvas.paste(im, ((i % cols) * size, (i // cols) * size))
    return canvas


def show(canvas):
    plt.figure(figsize=(12, 8))
    plt.imshow(canvas)
    plt.axis("off")
    return plt.gca()
