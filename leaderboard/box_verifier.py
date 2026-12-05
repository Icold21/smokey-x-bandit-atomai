"""Five-class box verifier: apple / banana / orange / pear / other.

The detector proposes boxes; this verifier looks at each crop and decides whether
the box is one of the four fruits or something else (background, other fruit). It
can re-label and reject boxes, which attacks the two remaining failure modes:
apple/pear confusion and false positives on other fruits.

Commands:
  python leaderboard/box_verifier.py build
  python leaderboard/box_verifier.py embed
  python leaderboard/box_verifier.py train
  python leaderboard/box_verifier.py evaluate --model rfdetr-m
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.pear_classifier import _backbone, _classify_crops, square_crop  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
CROPS = ROOT / "data" / "box_cls"
RESULTS = ROOT / "results"
CLASSES = ["apple", "banana", "orange", "pear", "other"]
SIZE = 160
CAP = 15000


def _crop_path(split, label, image_id, ann_id):
    return CROPS / split / label / f"{image_id}_{ann_id}.jpg"


def _save(im, box, split, label, image_id, ann_id, source, rows):
    crop = square_crop(im, box, 1.35)
    if crop is None:
        return
    out = _crop_path(split, label, image_id, ann_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out, quality=88)
    rows.append(dict(split=split, label=label, image_id=image_id, ann_id=ann_id,
                     source=source, path=str(out.relative_to(ROOT))))


def build(train_frac=0.9, seed=0):
    gt = json.load(open(DATA / "annotations" / "train.json"))
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    images = {im["id"]: im for im in gt["images"]}

    groups = sorted({(im.get("source", ""), im.get("group", im["id"])) for im in gt["images"]})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_train = int(len(groups) * train_frac)
    split_of = {g: ("train" if i < n_train else "val") for i, g in enumerate(groups)}

    rows = []
    per_class = Counter()
    print("building target crops")
    for im in gt["images"]:
        if per_class["apple"] >= CAP and per_class["banana"] >= CAP \
                and per_class["orange"] >= CAP and per_class["pear"] >= CAP:
            break
        path = DATA / "images" / im["file_name"]
        split = split_of[(im.get("source", ""), im.get("group", im["id"]))]
        with Image.open(path) as raw:
            raw = raw.convert("RGB")
            for a in by_img[im["id"]]:
                label = CLASSES[a["category_id"]]
                if per_class[label] >= CAP:
                    continue
                _save(raw, a["bbox"], split, label, im["id"], a["id"],
                      im.get("source", ""), rows)
                per_class[label] += 1

    # "Other" crops: random object-sized windows from scenes with no target box.
    print("building other crops")
    empty = [im for im in gt["images"] if not by_img[im["id"]]]
    rng.shuffle(empty)
    made = 0
    for im in empty:
        if made >= CAP:
            break
        path = DATA / "images" / im["file_name"]
        split = split_of[(im.get("source", ""), im.get("group", im["id"]))]
        with Image.open(path) as raw:
            raw = raw.convert("RGB")
            w, h = raw.size
            for k in range(3):
                if made >= CAP:
                    break
                bw = rng.uniform(0.08, 0.35) * w
                bh = bw * rng.uniform(0.7, 1.4)
                if bh > 0.7 * h:
                    continue
                x = rng.uniform(0, w - bw)
                y = rng.uniform(0, h - bh)
                crop = square_crop(raw, [x, y, bw, bh], 1.25)
                if crop is None:
                    continue
                out = CROPS / split / "other" / f"{im['id']}_{made}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                crop.save(out, quality=88)
                rows.append(dict(split=split, label="other", image_id=im["id"],
                                 ann_id=made, source=im.get("source", ""),
                                 path=str(out.relative_to(ROOT))))
                made += 1

    CROPS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CROPS / "meta.csv", index=False)
    print(pd.DataFrame(rows).groupby(["split", "label"]).size())


def embed(backbone="resnet18", batch=128):
    import torch
    from torchvision import transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, dim = _backbone(backbone)
    model = model.to(device)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    meta = pd.read_csv(CROPS / "meta.csv")
    for split in ("train", "val"):
        sub = meta[meta.split == split].reset_index(drop=True)
        xs = []
        with torch.inference_mode():
            for i in range(0, len(sub), batch):
                ims = [Image.open(ROOT / p).convert("RGB") for p in sub.path[i:i + batch]]
                x = torch.stack([tf(im) for im in ims]).to(device)
                xs.append(model(x).float().cpu().numpy())
        arr = np.concatenate(xs) if xs else np.zeros((0, dim), dtype=np.float32)
        np.save(CROPS / f"emb_{backbone}_{split}.npy", arr)
        print(split, arr.shape)


def train(backbone="resnet18"):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    meta = pd.read_csv(CROPS / "meta.csv")
    out = {}
    for split in ("train", "val"):
        sub = meta[meta.split == split].reset_index(drop=True)
        X = np.load(CROPS / f"emb_{backbone}_{split}.npy")
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        y = sub.label.map({c: i for i, c in enumerate(CLASSES)}).values
        out[split] = (X, y, sub)
    Xtr, ytr, _ = out["train"]
    Xva, yva, sub = out["val"]
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1))
    clf.fit(Xtr, ytr)
    p = clf.predict(Xva)
    print("val accuracy", round(accuracy_score(yva, p), 4))
    print(classification_report(yva, p, target_names=CLASSES, zero_division=0))
    print(confusion_matrix(yva, p))
    joblib.dump(clf, CROPS / f"clf_{backbone}.joblib")
    print("saved", CROPS / f"clf_{backbone}.joblib")


def _probs_for_preds(model, split, clf, min_score):
    import joblib
    import torch
    from torchvision import transforms

    gt = json.load(open(DATA / "annotations" / f"{split}.json"))
    images = {im["id"]: im for im in gt["images"]}
    preds = json.load(open(RESULTS / "preds" / f"{model}_{split}.json"))
    paths, idx = [], []
    for i, p in enumerate(preds):
        if p["score"] < min_score:
            continue
        rec = images[p["image_id"]]
        path = DATA / "images" / rec["file_name"]
        with Image.open(path) as im:
            crop = square_crop(im.convert("RGB"), p["bbox"], 1.45)
        if crop is None:
            continue
        out = CROPS / "tmp" / f"{model}_{split}_{i}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out, quality=88)
        paths.append(out)
        idx.append(i)

    clf = clf or joblib.load(CROPS / "clf_resnet18.joblib")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, _ = _backbone("resnet18")
    backbone = backbone.to(device)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    xs = []
    with torch.inference_mode():
        for i in range(0, len(paths), 128):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 128]]
            x = torch.stack([tf(im) for im in ims]).to(device)
            xs.append(backbone(x).float().cpu().numpy())
    if xs:
        X = np.concatenate(xs)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        mat = clf.predict_proba(X)
    else:
        mat = np.zeros((0, 5))
    full = np.full((len(preds), 5), np.nan, dtype=np.float32)
    full[idx] = mat
    np.save(RESULTS / "preds" / f"{model}_{split}_boxprob.npy", full)
    return preds, full


def _apply(preds, probs, reject_thr, min_prob):
    out = []
    for p, pr in zip(preds, probs):
        q = dict(p)
        if not np.isnan(pr).any():
            other = pr[4]
            fruit = int(np.argmax(pr[:4]))
            if other >= reject_thr:
                continue
            if pr[fruit] >= min_prob:
                q["category_id"] = fruit
        out.append(q)
    return out


def evaluate(model="rfdetr-m", split="test"):
    from leaderboard.evaluate import empty_metrics, eval_prf, evaluate as eval_boxes

    val = json.load(open(DATA / "annotations" / "val_tune.json"))
    test = json.load(open(DATA / "annotations" / "test.json"))
    row = json.load(open(RESULTS / f"{model}.json"))["row"]
    conf = row["conf"]
    val_preds, val_probs = _probs_for_preds(model, "val_tune", None, conf)
    test_preds, test_probs = _probs_for_preds(model, split, None, conf)

    best = (-1, None)
    # The grid only needs P/R/F1; full COCO mAP on 100k boxes per cell would
    # dominate the runtime and the memory footprint.
    names = ["apple", "banana", "orange", "pear"]
    for reject in np.arange(0.4, 0.96, 0.05):
        for minp in np.arange(0.2, 0.91, 0.1):
            m = eval_prf(val, _apply(val_preds, val_probs, reject, minp), names, conf)
            if m["macro_f1"] > best[0]:
                best = (m["macro_f1"], (float(reject), float(minp)))
    reject, minp = best[1]
    print(f"tuned on val_tune: macro F1 {best[0]:.4f} reject={reject:.2f} minp={minp:.2f}")
    fixed = _apply(test_preds, test_probs, reject, minp)
    full = eval_boxes(test, fixed, ["apple", "banana", "orange", "pear"], conf)
    common = eval_boxes(test, fixed, ["apple", "banana", "orange"], conf)
    empty_gt = DATA / "annotations" / "empty.json"
    empty = (empty_metrics(json.load(open(empty_gt)), fixed,
                           ["apple", "banana", "orange", "pear"], conf)
             if empty_gt.exists() else {})
    out = dict(model=f"{model}+boxverifier", base_model=model, reject_thr=reject,
               min_prob=minp, conf=conf, mAP50_3=common["mAP50"],
               mAP50_4=full["mAP50"], macro_f1_4=full["macro_f1"],
               pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
               pear_f1=full["per_class"].get("pear", {}).get("f1"),
               apple_f1=full["per_class"].get("apple", {}).get("f1"),
               orange_f1=full["per_class"].get("orange", {}).get("f1"),
               empty_fp_per_image=empty.get("empty_fp_per_image"),
               empty_fp_total=empty.get("empty_fp_total"),
               empty_fp_rate=empty.get("empty_fp_rate"))
    json.dump(dict(row=out, per_class=full["per_class"], ap=full["per_class_ap"],
                   empty=empty),
              open(RESULTS / f"{model}+boxverifier.json", "w"), indent=1)
    json.dump(fixed, open(RESULTS / "preds" / f"{model}+boxverifier_{split}.json", "w"))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    e = sub.add_parser("embed")
    e.add_argument("--backbone", default="resnet18")
    t = sub.add_parser("train")
    t.add_argument("--backbone", default="resnet18")
    a = sub.add_parser("evaluate")
    a.add_argument("--model", default="rfdetr-m")
    a.add_argument("--split", default="test")
    args = p.parse_args()
    if args.cmd == "build":
        build()
    elif args.cmd == "embed":
        embed(args.backbone)
    elif args.cmd == "train":
        train(args.backbone)
    else:
        evaluate(args.model, args.split)


if __name__ == "__main__":
    main()
