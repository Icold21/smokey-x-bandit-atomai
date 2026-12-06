"""Print the Markdown tables used by README.md and docs/benchmark.md.

Single source of truth: `results/leaderboard*.csv` plus the per-model JSON files.
Run after `run.py`, the ensembles and `slices.py`; paste the blocks into the docs.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def fmt(value, digits=3):
    if value is None:
        return "-"
    try:
        if pd.isna(value):
            return "-"
    except (TypeError, ValueError):
        pass
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(df, columns, headers, digits=3, sort=None, ascending=False):
    if sort:
        df = df.sort_values(sort, ascending=ascending)
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row.get(c), digits) for c in columns) + " |")
    return "\n".join(lines)


def main():
    lb = pd.read_csv(RESULTS / "leaderboard.csv")
    if "commercial" in lb.columns:
        lb = lb[lb.commercial.astype(bool)]
    base = lb[~lb.model.str.contains(r"\+", regex=True)]
    pearfix = lb[lb.model.str.contains(r"\+", regex=True)]

    print("### MAIN_3")
    print(table(base, ["model", "conf", "mAP50_3", "mAP50_95_3", "precision_3",
                       "recall_3", "macro_f1_3", "mean_iou_3", "mean_iou_gt_3",
                       "roc_auc_3", "mae_3"],
                ["Model", "conf", "mAP50", "mAP50:95", "P", "R", "F1", "IoU@TP",
                 "IoU@GT", "ROC-AUC", "MAE"], sort="mAP50_3"))

    print("\n### MAIN_4")
    print(table(base, ["model", "mAP50_4", "mAP50_95_4", "macro_f1_4", "mean_iou_4",
                       "mean_iou_gt_4", "roc_auc_4", "mAP50_hard", "empty_fp_per_image",
                       "pear_AP50"],
                ["Model", "mAP50_4", "mAP50:95_4", "Macro F1_4", "IoU@TP_4", "IoU@GT_4",
                 "ROC-AUC_4", "Hard mAP50", "Empty FP/img", "Pear AP50"], sort="mAP50_4"))

    if len(pearfix):
        print("\n### PEARFIX")
        cols = ["model", "pear_threshold", "reject_thr", "min_prob", "mAP50_3",
                "mAP50_4", "macro_f1_4", "pear_AP50", "pear_f1", "empty_fp_per_image"]
        headers = ["Model", "pear thr", "reject", "min p", "mAP50_3", "mAP50_4",
                   "Macro F1_4", "Pear AP50", "Pear F1", "Empty FP/img"]
        available = [(c, h) for c, h in zip(cols, headers) if c in pearfix.columns]
        print(table(pearfix, [c for c, _ in available],
                    [h for _, h in available], sort="mAP50_4"))

    hard = pd.read_csv(RESULTS / "leaderboard_hard.csv")
    if "commercial" in hard.columns:
        hard = hard[hard.commercial.astype(bool)]
    hard = hard[~hard.model.str.contains(r"\+", regex=True)]
    print("\n### HARD")
    print(table(hard, ["model", "hard3_mAP50", "hard3_mAP50_95", "hard3_precision",
                       "hard3_recall", "hard3_macro_f1", "hard3_mean_iou",
                       "hard3_mean_iou_gt", "hard3_roc_auc", "hard3_mae",
                       "hard4_mAP50", "hard4_macro_f1"],
                ["Model", "mAP50_3", "mAP50:95_3", "P_3", "R_3", "F1_3", "IoU@TP_3",
                 "IoU@GT_3", "ROC-AUC_3", "MAE_3", "mAP50_4", "F1_4"],
                sort="hard3_mAP50"))

    empty = pd.read_csv(RESULTS / "leaderboard_empty.csv")
    if "commercial" in empty.columns:
        empty = empty[empty.commercial.astype(bool)]
    empty = empty[~empty.model.str.contains(r"\+", regex=True)]
    print("\n### EMPTY")
    print(table(empty, ["model", "empty_images", "empty_fp_total", "empty_fp_per_image",
                        "empty_fp_rate", "empty_images_with_fp", "fp_apple", "fp_banana",
                        "fp_orange", "fp_pear", "empty_max_score_mean"],
                ["Model", "Images", "FP total", "FP/img", "FP rate", "Images with FP",
                 "apple", "banana", "orange", "pear", "mean max score"],
                sort="empty_fp_per_image"))

    occ_path = RESULTS / "leaderboard_occluded.csv"
    if occ_path.exists():
        occ = pd.read_csv(occ_path)
        print("\n### OCCLUDED")
        print(table(occ, ["model", "conf", "mAP50_3", "mAP50_4", "macro_f1_4",
                          "pear_AP50", "pear_f1", "images", "boxes"],
                    ["Model", "conf", "mAP50_3", "mAP50_4", "Macro F1_4", "Pear AP50",
                     "Pear F1", "Images", "Boxes"], sort="mAP50_4"))

    organizer_path = RESULTS / "leaderboard_organizer.csv"
    if organizer_path.exists():
        organizer = pd.read_csv(organizer_path)
        for clean_path in sorted(RESULTS.glob("organizer_clean_*.json")):
            clean = json.load(open(clean_path))["row"]
            organizer = pd.concat([organizer, pd.DataFrame([clean])], ignore_index=True)
        organizer["subset"] = organizer["subset"].replace(
            {"clean": "no overlap", "original": "all originals"})
        print("\n### ORGANIZER")
        print(table(organizer, ["model", "subset", "images", "gt_boxes", "mAP50",
                                "mAP50_95", "precision", "recall", "macro_f1", "mae"],
                    ["Model", "Subset", "Images", "Boxes", "mAP50", "mAP50:95",
                     "P", "R", "F1", "MAE"], sort="mAP50"))

    print("\n### PER_CLASS")
    rows = []
    for _, r in base.iterrows():
        data = json.load(open(RESULTS / f"{r.model}.json"))
        row = {"model": r.model}
        for c in ("apple", "banana", "orange", "pear"):
            row[f"{c}_f1"] = data["per_class"].get(c, {}).get("f1", 0.0)
            row[f"{c}_ap"] = data.get("ap", {}).get(c, {}).get("mAP50", 0.0)
        rows.append(row)
    print(table(pd.DataFrame(rows), ["model", "apple_f1", "banana_f1", "orange_f1", "pear_f1",
                                     "apple_ap", "banana_ap", "orange_ap", "pear_ap"],
                ["Model", "apple F1", "banana F1", "orange F1", "pear F1", "apple AP50",
                 "banana AP50", "orange AP50", "pear AP50"], sort="model", ascending=True))


if __name__ == "__main__":
    sys.exit(main())
