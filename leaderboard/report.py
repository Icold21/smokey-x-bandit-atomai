"""Render the leaderboard CSV as markdown tables for the README docs."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "leaderboard.csv"


def fmt(v, nd=3):
    if pd.isna(v):
        return "—"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v.is_integer():
        return str(int(v))
    return f"{v:.{nd}f}"


def table(df, cols, headers):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    df = pd.read_csv(CSV).sort_values("mAP50_3", ascending=False)
    single = df[df.kind != "ensemble"]
    ens = df[df.kind == "ensemble"]

    common = table(
        single,
        ["model", "conf", "mAP50_3", "mAP50_95_3", "precision_3", "recall_3",
         "macro_f1_3", "mean_iou_3", "mean_iou_gt_3", "roc_auc_3", "mae_3"],
        ["Model", "conf", "mAP50", "mAP50:95", "P", "R", "F1", "IoU@TP", "IoU@GT",
         "ROC-AUC", "MAE"])
    robust = table(
        df,
        ["model", "mAP50_4", "mAP50_95_4", "macro_f1_4", "mean_iou_4",
         "mean_iou_gt_4", "roc_auc_4", "mAP50_hard", "empty_fp_per_image", "pear_AP50"],
        ["Model", "mAP50_4", "mAP50:95_4", "Macro F1_4", "IoU@TP_4", "IoU@GT_4",
         "ROC-AUC_4", "Hard mAP50", "Empty FP/img", "Pear AP50"])
    weights = None
    path = ROOT / "results" / "ens_weighted_weights.json"
    if path.exists():
        import json
        w = json.load(open(path))
        names = ["apple", "banana", "orange", "pear"]
        lines = ["| Model | apple | banana | orange | pear |", "| --- | --- | --- | --- | --- |"]
        for model, by_class in w.items():
            if not by_class:
                continue
            vals = [f"{by_class.get(str(i), by_class.get(i, 0)):.2f}" for i in range(4)]
            lines.append(f"| {model} | " + " | ".join(vals) + " |")
        weights = "\n".join(lines)

    print("## Common classes\n")
    print(common)
    print("\n## Four classes and robustness summary\n")
    print(robust)

    hard_path = ROOT / "results" / "leaderboard_hard.csv"
    if hard_path.exists():
        h = pd.read_csv(hard_path).sort_values("hard3_mAP50", ascending=False)
        print("\n## Hard-label slice\n")
        print(table(
            h,
            ["model", "hard3_mAP50", "hard3_mAP50_95", "hard3_precision",
             "hard3_recall", "hard3_macro_f1", "hard3_mean_iou",
             "hard3_mean_iou_gt", "hard3_roc_auc", "hard3_mae",
             "hard4_mAP50", "hard4_macro_f1"],
            ["Model", "mAP50_3", "mAP50:95_3", "P_3", "R_3", "F1_3",
             "IoU@TP_3", "IoU@GT_3", "ROC-AUC_3", "MAE_3", "mAP50_4", "F1_4"]))

    empty_path = ROOT / "results" / "leaderboard_empty.csv"
    if empty_path.exists():
        e = pd.read_csv(empty_path).sort_values("empty_fp_per_image")
        print("\n## Empty-scene slice\n")
        print(table(
            e,
            ["model", "empty_images", "empty_fp_total", "empty_fp_per_image",
             "empty_fp_rate", "empty_images_with_fp", "fp_apple", "fp_banana",
             "fp_orange", "fp_pear", "empty_max_score_mean"],
            ["Model", "Images", "FP total", "FP/img", "FP rate", "Images with FP",
             "apple", "banana", "orange", "pear", "mean max score"]))

    if weights:
        print("\n## Weighted ensemble weights\n")
        print(weights)


if __name__ == "__main__":
    sys.exit(main())
