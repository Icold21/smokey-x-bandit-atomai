import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaderboard.evaluate import empty_metrics, evaluate, tune  # noqa: E402
from leaderboard.models import ALL, COCO3, MODELS  # noqa: E402

DATA = ROOT / "data" / "fruitbench"
RESULTS = ROOT / "results"


def load_gt(split):
    return json.load(open(DATA / "annotations" / f"{split}.json"))


def load_preds(model, split):
    return json.load(open(RESULTS / "preds" / f"{model}_{split}.json"))


def result(model):
    path = RESULTS / f"{model}.json"
    return json.load(open(path))["row"] if path.exists() else None


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0


def nms(preds, thr=0.5):
    out = []
    keys = {(p["image_id"], p["category_id"]) for p in preds}
    for key in keys:
        group = sorted([p for p in preds if (p["image_id"], p["category_id"]) == key],
                       key=lambda p: p["score"], reverse=True)
        keep = []
        for p in group:
            if all(iou(p["bbox"], q["bbox"]) < thr for q in keep):
                keep.append(p)
        out += keep
    return out


def collect(members, split):
    """Filter each member at its own tuned threshold and concatenate."""
    out = []
    for model, classes in members:
        row = result(model)
        if row is None:
            continue
        out += [p for p in load_preds(model, split)
                if p["category_id"] in classes and p["score"] >= row["conf"]]
    return out


def score(name, val_preds, test_preds, classes, has_pear):
    conf = tune(load_gt("val"), val_preds, classes)
    common = evaluate(load_gt("test"), test_preds, COCO3, conf)
    full = evaluate(load_gt("test"), test_preds, ALL, conf) if has_pear else None
    hard = evaluate(load_gt("hard"), test_preds, COCO3, conf) if (DATA / "annotations/hard.json").exists() else {}
    empty = empty_metrics(load_gt("empty"), test_preds, classes, conf) if (DATA / "annotations/empty.json").exists() else {}
    row = dict(
        model=name, kind="ensemble", open_vocab=has_pear, conf=round(conf, 2),
        mAP50_3=common["mAP50"], mAP50_95_3=common["mAP50_95"],
        macro_f1_3=common["macro_f1"], precision_3=common["precision"],
        recall_3=common["recall"], mae_3=common["mae"],
        mAP50_hard=hard.get("mAP50"), mAP50_95_hard=hard.get("mAP50_95"),
        macro_f1_hard=hard.get("macro_f1"), mae_hard=hard.get("mae"),
        empty_fp_per_image=empty.get("empty_fp_per_image"),
        empty_fp_rate=empty.get("empty_fp_rate"), empty_images=empty.get("empty_images"),
        mAP50_4=full["mAP50"] if full else None,
        mAP50_95_4=full["mAP50_95"] if full else None,
        macro_f1_4=full["macro_f1"] if full else None,
        mae_4=full["mae"] if full else None,
        pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50") if full else None,
        latency_ms=None,
    )
    json.dump(dict(row=row, per_class=common["per_class"], hard=hard.get("per_class"),
                   pear=full["per_class"].get("pear") if full else None),
              open(RESULTS / f"{name}.json", "w"), indent=1)
    return row


def main():
    rows = []
    available = {m: result(m) for m in MODELS}
    three = sorted([m for m, r in available.items()
                    if r and all(c in MODELS[m]["classes"] for c in COCO3)
                    and r["mAP50_3"] == r["mAP50_3"]],
                   key=lambda m: available[m]["mAP50_3"], reverse=True)
    openv = [m for m, r in available.items() if r and r["open_vocab"]]
    best_open = max(openv, key=lambda m: available[m]["pear_AP50"] or 0) if openv else None
    if not three:
        print("no single-model results yet")
        return

    # 1. Best model per class. Pear only comes from an open-vocabulary model.
    route = []
    for cid, name in enumerate(["apple", "banana", "orange"]):
        pool = [m for m in three if name in MODELS[m]["classes"]]
        if pool:
            best = max(pool, key=lambda m: json.load(open(RESULTS / f"{m}.json"))["per_class"][name]["f1"])
            route.append((best, [cid]))
    if best_open:
        route.append((best_open, [3]))
    if route:
        rows.append(score("ens_route", collect(route, "val"), collect(route, "test"),
                          ALL if best_open else COCO3, bool(best_open)))

    # 2. Union of the strongest three-class models, pear from the best open model.
    union = [(m, [0, 1, 2]) for m in three[:3]]
    if best_open:
        union.append((best_open, [3]))
    rows.append(score("ens_union", nms(collect(union, "val")), nms(collect(union, "test")),
                      ALL if best_open else COCO3, bool(best_open)))

    # 3. One strong three-class model + pear from the best open model.
    if best_open:
        pair = [(three[0], [0, 1, 2]), (best_open, [3])]
        rows.append(score("ens_best_plus_pear", collect(pair, "val"), collect(pair, "test"),
                          ALL, True))

    path = RESULTS / "leaderboard.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and "model" in old:
        old = old[~old.model.isin([r["model"] for r in rows])]
    df = pd.concat([old, pd.DataFrame(rows)]).sort_values("mAP50_3", ascending=False)
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
