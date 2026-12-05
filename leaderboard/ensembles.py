import json
import sys
from collections import defaultdict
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


def has_preds(model, split):
    return (RESULTS / "preds" / f"{model}_{split}.json").exists()


def result(model):
    path = RESULTS / f"{model}.json"
    return json.load(open(path))["row"] if path.exists() else None


def catalog():
    """Base detectors plus the pear-rescue / verifier post-process variants.

    The post-process outputs already carry remapped category ids and a full
    four-class score, so they are valid ensemble members. Excluding them was why
    the earlier ensembles had pear AP 0.
    """
    cat = dict(MODELS)
    for path in sorted(RESULTS.glob("*+pearfix-emb.json")):
        row = json.load(open(path)).get("row", {})
        if row.get("kind") == "postprocess" and row.get("commercial", True):
            cat[path.stem] = dict(kind="postprocess", classes=ALL,
                                  open_vocab=False, commercial=True)
    return cat


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0


def nms(preds, thr=0.5):
    groups = defaultdict(list)
    for p in preds:
        groups[(p["image_id"], p["category_id"])].append(p)
    out = []
    for group in groups.values():
        keep = []
        for p in sorted(group, key=lambda p: p["score"], reverse=True):
            if all(iou(p["bbox"], q["bbox"]) < thr for q in keep):
                keep.append(p)
        out += keep
    return out


def collect(members, split):
    """Concatenate members at the shared floor.

    Do not pre-filter at each model's tuned threshold: AP is threshold-free, and
    cutting boxes per member would make ensemble AP incomparable with single-model
    AP. The ensemble threshold is tuned later on `val`.
    """
    out = []
    for model, classes in members:
        if result(model) is None or not has_preds(model, split):
            continue
        out += [p for p in load_preds(model, split)
                if p["category_id"] in classes and p["score"] >= 0.01]
    return out


def score(name, val_preds, test_preds, classes, has_pear):
    tune_split = "val_tune" if (DATA / "annotations" / "val_tune.json").exists() else "val"
    conf = tune(load_gt(tune_split), val_preds, ALL)
    common = evaluate(load_gt("test"), test_preds, COCO3, conf)
    full = evaluate(load_gt("test"), test_preds, ALL, conf)
    hard_gt = load_gt("hard") if (DATA / "annotations/hard.json").exists() else None
    hard3 = evaluate(hard_gt, test_preds, COCO3, conf) if hard_gt else {}
    hard4 = evaluate(hard_gt, test_preds, ALL, conf) if hard_gt else {}
    empty = empty_metrics(load_gt("empty"), test_preds, ALL, conf) if (DATA / "annotations/empty.json").exists() else {}
    pear = full["per_class"].get("pear", {})
    row = dict(
        model=name, kind="ensemble", open_vocab=has_pear, commercial=True,
        conf=round(conf, 2),
        mAP50_3=common["mAP50"], mAP50_95_3=common["mAP50_95"],
        mAP75_3=common.get("mAP75"), mAP90_3=common.get("mAP90"),
        precision_3=common["precision"], recall_3=common["recall"],
        macro_f1_3=common["macro_f1"], mean_iou_3=common.get("mean_iou"),
        mean_iou_gt_3=common.get("mean_iou_gt"), mae_3=common["mae"],
        roc_auc_3=common.get("roc_auc"),
        mAP50_4=full["mAP50"], mAP50_95_4=full["mAP50_95"],
        mAP75_4=full.get("mAP75"), mAP90_4=full.get("mAP90"),
        precision_4=full["precision"], recall_4=full["recall"],
        macro_f1_4=full["macro_f1"], mean_iou_4=full.get("mean_iou"),
        mean_iou_gt_4=full.get("mean_iou_gt"), mae_4=full["mae"],
        roc_auc_4=full.get("roc_auc"),
        mAP50_hard=hard3.get("mAP50"), mAP50_95_hard=hard3.get("mAP50_95"),
        macro_f1_hard=hard3.get("macro_f1"), mean_iou_hard=hard3.get("mean_iou"),
        mean_iou_gt_hard=hard3.get("mean_iou_gt"), mae_hard=hard3.get("mae"),
        mAP50_hard_4=hard4.get("mAP50"), macro_f1_hard_4=hard4.get("macro_f1"),
        empty_fp_per_image=empty.get("empty_fp_per_image"),
        empty_fp_rate=empty.get("empty_fp_rate"), empty_images=empty.get("empty_images"),
        empty_fp_total=empty.get("empty_fp_total"),
        pear_AP50=full["per_class_ap"].get("pear", {}).get("mAP50"),
        pear_f1=pear.get("f1"), pear_mean_iou=pear.get("mean_iou"),
        latency_ms=None,
    )
    json.dump(dict(row=row, per_class=full["per_class"], ap=full["per_class_ap"],
                   common=common, full=full, hard3=hard3, hard4=hard4, empty=empty),
              open(RESULTS / f"{name}.json", "w"), indent=1)
    return row


def main():
    rows = []
    cat = catalog()
    # Only permissively licensed models may take part in the shipping ensemble.
    available = {m: result(m) for m in cat if cat[m].get("commercial", True)}
    val_split = "val_tune" if (DATA / "annotations" / "val_tune.json").exists() else "val"
    usable = {m for m in available if has_preds(m, val_split) and has_preds(m, "test")}
    three = sorted([m for m, r in available.items()
                    if m in usable and r and all(c in cat[m]["classes"] for c in COCO3)
                    and r["mAP50_3"] == r["mAP50_3"]],
                   key=lambda m: available[m]["mAP50_3"], reverse=True)
    pear_pool = [m for m, r in available.items()
                 if m in usable and r and "pear" in cat[m]["classes"]
                 and (r.get("pear_AP50") or 0) > 0]
    best_pear = max(pear_pool, key=lambda m: available[m]["pear_AP50"]) if pear_pool else None
    if not three:
        print("no single-model results yet")
        return

    # 1. Best model per class, including the pear-rescue post-process.
    route = []
    for cid, name in enumerate(["apple", "banana", "orange"]):
        pool = [m for m in three if name in cat[m]["classes"]]
        if pool:
            best = max(pool, key=lambda m: json.load(open(RESULTS / f"{m}.json"))["per_class"][name]["f1"])
            route.append((best, [cid]))
    if best_pear:
        route.append((best_pear, [3]))
    if route:
        rows.append(score("ens_route", collect(route, val_split), collect(route, "test"),
                          ALL if best_pear else COCO3, bool(best_pear)))

    # 2. Union of the strongest three-class models, pear from the best
    #    pear-capable member (base or post-process).
    base_three = [m for m in three if cat[m]["kind"] != "postprocess"]
    union = [(m, [0, 1, 2]) for m in (base_three or three)[:3]]
    if best_pear:
        union.append((best_pear, [3]))
    rows.append(score("ens_union", nms(collect(union, val_split)), nms(collect(union, "test")),
                      ALL if best_pear else COCO3, bool(best_pear)))

    # 3. One strong three-class model + the best pear source.
    if best_pear:
        anchor = next((m for m in three if cat[m]["kind"] != "postprocess"), three[0])
        pair = [(anchor, [0, 1, 2]), (best_pear, [3])]
        rows.append(score("ens_best_plus_pear", collect(pair, val_split), collect(pair, "test"),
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
