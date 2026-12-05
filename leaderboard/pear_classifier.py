"""Apple/pear crop classifier on frozen embeddings plus a statistical baseline.

The detectors already localise most pears but label them as apples. This module
turns every apple/pear box into a crop, extracts a frozen image embedding, and
trains a small classifier. It is a post-processor, not a detector: it only changes
the class of existing boxes.

Usage:
  python leaderboard/pear_classifier.py build
  python leaderboard/pear_classifier.py embed
  python leaderboard/pear_classifier.py stats
  python leaderboard/pear_classifier.py train
  python leaderboard/pear_classifier.py apply --model grounding-dino-t
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "fruitbench"
CROPS = ROOT / "data" / "pear_cls"
RESULTS = ROOT / "results"
LABELS = {"apple": 0, "pear": 1}
NAMES = {0: "apple", 1: "pear"}
SIZE = 160


def crop_path(split, label, image_id, ann_id):
    return CROPS / split / label / f"{image_id}_{ann_id}.jpg"


def square_crop(im, box, scale=1.35):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * scale
    x1, y1 = int(cx - side / 2), int(cy - side / 2)
    x2, y2 = int(cx + side / 2), int(cy + side / 2)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(im.width, x2), min(im.height, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return im.crop((x1, y1, x2, y2)).resize((SIZE, SIZE), Image.BILINEAR)


def build(scale=1.35):
    rows = []
    for split in ("train", "val", "test"):
        gt = json.load(open(DATA / "annotations" / f"{split}.json"))
        cats = {c["id"]: c["name"] for c in gt["categories"]}
        images = {im["id"]: im for im in gt["images"]}
        for a in gt["annotations"]:
            name = cats[a["category_id"]]
            if name not in LABELS:
                continue
            rec = images[a["image_id"]]
            path = DATA / "images" / rec["file_name"]
            with Image.open(path) as im:
                im = im.convert("RGB")
                crop = square_crop(im, a["bbox"], scale)
            if crop is None:
                continue
            out = crop_path(split, name, a["image_id"], a["id"])
            out.parent.mkdir(parents=True, exist_ok=True)
            crop.save(out, quality=88)
            rows.append(dict(split=split, image_id=a["image_id"], ann_id=a["id"],
                             label=name, source=rec.get("source", ""),
                             path=str(out.relative_to(ROOT)),
                             x=a["bbox"][0], y=a["bbox"][1],
                             w=a["bbox"][2], h=a["bbox"][3]))
    CROPS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CROPS / "meta.csv", index=False)
    print(pd.DataFrame(rows).groupby(["split", "label"]).size())


def _backbone(name):
    import torch
    from torchvision import models

    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity()
        dim = 512
    elif name == "mobilenet":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[-1] = torch.nn.Identity()
        dim = 960
    else:
        raise SystemExit(f"unknown backbone {name}")
    return m.eval(), dim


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
    out = {}
    for split in ("train", "val", "test"):
        sub = meta[meta.split == split].reset_index(drop=True)
        xs = []
        with torch.inference_mode():
            for i in range(0, len(sub), batch):
                ims = [Image.open(ROOT / p).convert("RGB") for p in sub.path[i:i + batch]]
                x = torch.stack([tf(im) for im in ims]).to(device)
                xs.append(model(x).float().cpu().numpy())
        out[split] = np.concatenate(xs) if xs else np.zeros((0, dim), dtype=np.float32)
        np.save(CROPS / f"emb_{backbone}_{split}.npy", out[split])
        print(split, out[split].shape)
    meta.to_csv(CROPS / "meta.csv", index=False)


def _pixel_features(path):
    """Cheap statistical description of one crop: colour + geometry + texture."""
    im = Image.open(ROOT / path).convert("RGB").resize((96, 96))
    a = np.asarray(im, dtype=np.float32) / 255.0
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    feats = []
    for arr in (a, hsv):
        feats += list(arr.mean((0, 1))) + list(arr.std((0, 1)))
        for c in range(3):
            hist, _ = np.histogram(arr[:, :, c], bins=12, range=(0, 1), density=True)
            feats += list(hist)
    g = a.mean(2)
    feats += [float(np.abs(np.diff(g, axis=0)).mean()), float(np.abs(np.diff(g, axis=1)).mean()),
              float(g.std())]
    return np.array(feats, dtype=np.float32)


def stats():
    meta = pd.read_csv(CROPS / "meta.csv")
    for split in ("train", "val", "test"):
        sub = meta[meta.split == split]
        X = np.stack([_pixel_features(p) for p in sub.path])
        np.save(CROPS / f"stats_{split}.npy", X)
        print(split, X.shape)


def _train_matrix(split, kind):
    meta = pd.read_csv(CROPS / "meta.csv")
    sub = meta[meta.split == split].reset_index(drop=True)
    if kind == "emb":
        X = np.load(CROPS / f"emb_resnet18_{split}.npy")
    else:
        X = np.load(CROPS / f"stats_{split}.npy")
    y = (sub.label == "pear").astype(int).values
    return X, y


def train(kind="emb"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    Xtr, ytr = _train_matrix("train", kind)
    Xva, yva = _train_matrix("val", kind)
    if kind == "emb":
        Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8)
        Xva = Xva / (np.linalg.norm(Xva, axis=1, keepdims=True) + 1e-8)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1))
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xva)[:, 1]
    print(kind, "val AUC", round(roc_auc_score(yva, p), 4),
          "acc", round(accuracy_score(yva, p > 0.5), 4),
          "pear F1", round(f1_score(yva, p > 0.5), 4),
          "n", len(ytr), dict(zip(*np.unique(ytr, return_counts=True))))
    out = CROPS / f"clf_{kind}.joblib"
    joblib.dump(clf, out)
    print("saved", out)


def _classify_crops(paths, kind, clf):
    if kind == "emb":
        import torch
        from torchvision import transforms

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = _backbone("resnet18")
        model = model.to(device)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        xs = []
        with torch.inference_mode():
            for i in range(0, len(paths), 128):
                ims = [Image.open(p).convert("RGB") for p in paths[i:i + 128]]
                x = torch.stack([tf(im) for im in ims]).to(device)
                xs.append(model(x).float().cpu().numpy())
        X = np.concatenate(xs)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    else:
        X = np.stack([_pixel_features(p) for p in paths])
    return clf.predict_proba(X)[:, 1]


def pear_probs(model="grounding-dino-t", kind="emb", split="test", min_score=0.0):
    """Class probability for every apple/pear prediction; NaN for other classes.

    Predictions below `min_score` are skipped: they can never survive the tuned
    confidence threshold, so classifying them would only waste crops and GPU time.
    """
    import joblib

    clf = joblib.load(CROPS / f"clf_{kind}.joblib")
    gt = json.load(open(DATA / "annotations" / f"{split}.json"))
    images = {im["id"]: im for im in gt["images"]}
    preds = json.load(open(RESULTS / "preds" / f"{model}_{split}.json"))
    tmp = CROPS / "tmp"
    if tmp.exists():
        for old in tmp.glob(f"{model}_{split}_*.jpg"):
            old.unlink()
    paths, idx = [], []
    for i, p in enumerate(preds):
        if p["category_id"] not in (0, 3) or p["score"] < min_score:
            continue
        rec = images[p["image_id"]]
        path = DATA / "images" / rec["file_name"]
        with Image.open(path) as im:
            im = im.convert("RGB")
            crop = square_crop(im, p["bbox"], 1.35)
        if crop is None:
            continue
        out = CROPS / "tmp" / f"{model}_{split}_{i}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out, quality=88)
        paths.append(out)
        idx.append(i)
    prob = _classify_crops(paths, kind, clf)
    arr = np.full(len(preds), np.nan, dtype=np.float32)
    arr[idx] = prob
    np.save(RESULTS / "preds" / f"{model}_{split}_pearprob.npy", arr)
    return preds, arr


def postprocess(model="grounding-dino-t", kind="emb"):
    from leaderboard.evaluate import empty_metrics, evaluate, eval_prf

    row = json.load(open(RESULTS / f"{model}.json"))["row"]
    conf = row["conf"]
    tune_split = "val_tune" if (DATA / "annotations/val_tune.json").exists() else "val"
    val_preds, val_p = pear_probs(model, kind, tune_split, min_score=conf)
    test_preds, test_p = pear_probs(model, kind, "test", min_score=conf)
    val_gt = json.load(open(DATA / f"annotations/{tune_split}.json"))
    test_gt = json.load(open(DATA / "annotations/test.json"))

    def relabel(preds, probs, thr):
        out = []
        for p, pr in zip(preds, probs):
            q = dict(p)
            if not np.isnan(pr):
                q["category_id"] = 3 if pr >= thr else 0
            out.append(q)
        return out

    best = (-1, 0.5, None)
    for thr in np.arange(0.05, 0.96, 0.05):
        m = eval_prf(val_gt, relabel(val_preds, val_p, float(thr)), ["apple", "banana", "orange", "pear"], conf)
        if m["macro_f1"] > best[0]:
            best = (m["macro_f1"], float(thr), m)
    print(f"{model} {kind}: val macro F1 {best[0]:.4f} at pear threshold {best[1]:.2f}")

    COCO3 = ["apple", "banana", "orange"]
    fixed_val = relabel(val_preds, val_p, best[1])
    json.dump(fixed_val, open(RESULTS / "preds" /
                             f"{model}+pearfix-{kind}_val_tune.json", "w"))
    fixed = relabel(test_preds, test_p, best[1])
    full = evaluate(test_gt, fixed, ["apple", "banana", "orange", "pear"], conf)
    common = evaluate(test_gt, fixed, COCO3, conf)
    hard_path = DATA / "annotations" / "hard.json"
    hard_gt = json.load(open(hard_path)) if hard_path.exists() else None
    hard3 = evaluate(hard_gt, fixed, COCO3, conf) if hard_gt else {}
    hard4 = evaluate(hard_gt, fixed, ["apple", "banana", "orange", "pear"], conf) if hard_gt else {}
    empty_path = DATA / "annotations" / "empty.json"
    empty = empty_metrics(json.load(open(empty_path)), fixed,
                          ["apple", "banana", "orange", "pear"], conf) if empty_path.exists() else {}
    pear = full["per_class"].get("pear", {})
    out = dict(
        model=f"{model}+pearfix-{kind}", base_model=model, kind="postprocess",
        commercial=row.get("commercial", True), pear_threshold=best[1], conf=conf,
        mAP50_3=common["mAP50"], mAP50_95_3=common["mAP50_95"],
        precision_3=common["precision"], recall_3=common["recall"],
        macro_f1_3=common["macro_f1"], mean_iou_3=common["mean_iou"],
        mean_iou_gt_3=common["mean_iou_gt"], mae_3=common["mae"],
        roc_auc_3=common["roc_auc"],
        mAP50_4=full["mAP50"], mAP50_95_4=full["mAP50_95"],
        precision_4=full["precision"], recall_4=full["recall"],
        macro_f1_4=full["macro_f1"], mean_iou_4=full["mean_iou"],
        mean_iou_gt_4=full["mean_iou_gt"], mae_4=full["mae"],
        roc_auc_4=full["roc_auc"],
        mAP50_hard=hard3.get("mAP50"), mAP50_95_hard=hard3.get("mAP50_95"),
        macro_f1_hard=hard3.get("macro_f1"), mean_iou_hard=hard3.get("mean_iou"),
        mean_iou_gt_hard=hard3.get("mean_iou_gt"), mae_hard=hard3.get("mae"),
        mAP50_hard_4=hard4.get("mAP50"), macro_f1_hard_4=hard4.get("macro_f1"),
        empty_fp_per_image=empty.get("empty_fp_per_image"),
        empty_fp_rate=empty.get("empty_fp_rate"), empty_images=empty.get("empty_images"),
        empty_fp_total=empty.get("empty_fp_total"),
        pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
        pear_f1=pear.get("f1"), pear_precision=pear.get("precision"),
        pear_recall=pear.get("recall"),
        apple_f1=full["per_class"].get("apple", {}).get("f1"),
        apple_AP50=full["per_class_ap"].get("apple", {}).get("mAP50"),
    )
    json.dump(dict(row=out, per_class=full["per_class"], ap=full["per_class_ap"],
                   hard3=hard3, hard4=hard4, empty=empty),
              open(RESULTS / f"{out['model']}.json", "w"), indent=1)
    json.dump(fixed, open(RESULTS / "preds" / f"{out['model']}_test.json", "w"))

    # Keep the main leaderboard in sync; otherwise the pearfix row would only
    # live in its own JSON.
    import pandas as pd

    path = RESULTS / "leaderboard.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and "model" in old:
        old = old[~old.model.isin([out["model"]])]
    pd.concat([old, pd.DataFrame([out])]).sort_values("mAP50_3", ascending=False).to_csv(
        path, index=False)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--scale", type=float, default=1.35)
    e = sub.add_parser("embed")
    e.add_argument("--backbone", default="resnet18")
    sub.add_parser("stats")
    t = sub.add_parser("train")
    t.add_argument("--kind", default="emb", choices=["emb", "stats"])
    a = sub.add_parser("postprocess")
    a.add_argument("--model", default="grounding-dino-t")
    a.add_argument("--kind", default="emb", choices=["emb", "stats"])
    args = p.parse_args()
    if args.cmd == "build":
        build(args.scale)
    elif args.cmd == "embed":
        embed(args.backbone)
    elif args.cmd == "stats":
        stats()
    elif args.cmd == "train":
        train(args.kind)
    elif args.cmd == "postprocess":
        postprocess(args.model, args.kind)


if __name__ == "__main__":
    main()
