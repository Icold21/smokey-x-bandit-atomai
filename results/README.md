# Results

The primary benchmark is the frozen balanced holdout in `leaderboard.csv`; every
model decision is based on it. The other tables are views of the same holdout, and
the 200-photo set is a secondary required check.

Seven generated leaderboards:

- `leaderboard.csv`: overall frozen test, one row per model/ensemble (primary);
- `leaderboard_normal.csv`: the 1,429 regular single-class scenes;
- `leaderboard_hard.csv`: the 298 hard-labeled test images;
- `leaderboard_empty.csv`: the 453 empty scenes;
- `leaderboard_mixed.csv`: the 31 mixed-class scenes;
- `leaderboard_occluded.csv`: the 121-image occluded sub-view (report only);
- `leaderboard_organizer.csv`: the organisers' external held-out set, original
  images only (287 photos); written by `leaderboard/eval_organizer.py`.

`submission_val_<model>.json` is a separate quality check on the 50-frame
validation part of the required 200-photo set (written by
`leaderboard/eval_submission.py`, not part of the balanced holdout). It stores
mAP50, mAP50:95, macro precision/recall/F1, count MAE and the per-class breakdown.

`leaderboard_organizer.csv` is the external check on the organisers' set:
287 original photos (492 boxes), threshold frozen at 0.41, no tuning. The table
uses the same COCO metrics plus `exact_image_accuracy`, the share of photos whose
per-class counts match exactly. The 19 photos within 8 dHash bits of the internal
pool are explained in the README and listed in `organizer_overlap.json`; the
no-overlap 268-photo view is kept in `organizer_clean_<model>.json` as a secondary
check, not as a leaderboard row. `organizer_<model>.json` keeps the main per-class
blocks, protocol and annotation SHA-256. Empty-scene and ROC-AUC columns are empty
because every image in that set contains fruit.

`leaderboard.csv` is written by `leaderboard/run.py`, `leaderboard/ensembles.py`
and `leaderboard/pear_classifier.py postprocess`; `leaderboard/box_verifier.py`
writes per-model JSON rows that are kept separate from the shipping table. The
hard/empty tables are written by `leaderboard/slices.py`, the occluded table by
`leaderboard/occluded_eval.py`, the organiser table by
`leaderboard/eval_organizer.py`, and `leaderboard/tables.py` renders the Markdown
blocks used in the docs. Do not edit the CSVs by hand.

All box metrics use the frozen `test` holdout and a confidence threshold tuned on
`val_tune` (val without the banana-heavy LVIS validation slice). The working IoU is
0.50, as required by the task. `dev` is reserved for ensemble weight fitting; the
shipping model does not use it. The holdout is class-balanced to ~1,200 instances
per class and is audited against train/val/dev for file, group and dHash overlap
(`datasets/holdout_audit.py`).

## Overall columns

- `model`, `kind`, `open_vocab`, `commercial`, `conf`: model key, adapter family,
  whether it can output pear, whether its licence allows a closed commercial
  product, and the val-tuned confidence threshold. Rows with `commercial=False`
  (YOLO11m, YOLO-World) are filtered out of every shipping table by
  `leaderboard/tables.py` and are not part of the committed results;
- `mAP50_3`, `mAP50_95_3`, `mAP75_3`, `mAP90_3`: COCO AP on apple/banana/orange at
  different IoU thresholds;
- `precision_3`, `recall_3`, `macro_f1_3`, `mean_iou_3`, `mean_iou_gt_3`, `mae_3`,
  `roc_auc_3`: working-point metrics at IoU 0.50. `mean_iou_3` is the mean IoU of
  true-positive matches; `mean_iou_gt_3` divides matched IoU mass by all GT boxes,
  so misses count as zero; `mae_3` is the per-class count error averaged over the
  three classes; `roc_auc_3` is image-level presence ranking;
- `mAP50_4`, `mAP50_95_4`, `mAP75_4`, `mAP90_4`, `precision_4`, `recall_4`,
  `macro_f1_4`, `mean_iou_4`, `mean_iou_gt_4`, `mae_4`, `roc_auc_4`: the same
  metrics over all four classes. Closed-set models have no pear head, so their pear
  AP and F1 are 0. `roc_auc_4` is image-level presence ranking on the 453 empty
  scenes vs 1,835 images with fruit; it is threshold-free and is not a box-quality
  metric;
- `mAP50_hard`, `mAP50_hard_4`, `macro_f1_hard`, `macro_f1_hard_4`: summary of the
  hard slice (the full table is in `leaderboard_hard.csv`);
- `empty_fp_per_image`, `empty_fp_rate`, `empty_fp_total`, `empty_images`: summary
  of the empty slice (the full table is in `leaderboard_empty.csv`);
- `pear_AP50`, `pear_f1`, `pear_mean_iou`: the pear gap in isolation;
- `latency_ms`: mean per-image inference time, warm-up excluded.

## Hard-label columns

- `hard3_*`: three-class metrics on the 298 hard images;
- `hard4_*`: four-class metrics on the same images (closed models get pear = 0).

## Empty-scene columns

- `empty_images`, `empty_fp_total`, `empty_fp_per_image`, `empty_fp_rate`,
  `empty_images_with_fp`: false-positive counts at the tuned threshold;
- `fp_apple`, `fp_banana`, `fp_orange`, `fp_pear`: which class the false positives
  were assigned to;
- `empty_max_score_mean`, `empty_max_score_p90`: threshold-free max-score
  distribution, useful for an empty-scene veto.

`<model>.json` keeps the per-class metrics, per-class AP, and the full
`common`/`full`/`hard3`/`hard4`/`empty` blocks. A pear-rescue row is named
`<model>+pearfix-emb` or `<model>+pearfix-stats`: same detector, apple/pear boxes
re-labelled by the crop classifier. It keeps `pear_threshold` and the same metric
blocks, so it drops into the same tables. A `+boxverifier` row applies the
five-class crop verifier (apple/banana/orange/pear/other) on top of a detector
or pearfix row; `reject_thr` and `min_prob` are tuned on `val_tune` only.
`rfdetr-m-ft` is the four-class RF-DETR-M fine-tune (see `docs/finetune.md`).
Missing `+pearfix-emb_val_tune.json` predictions are rebuilt deterministically
from the cached probability arrays by `leaderboard/regen_pearfix_val.py`.
`ens_weighted_weights.json` stores the fitted per-class/per-model ensemble weights.
Raw predictions live in `results/preds/` and are ignored by git because they are
large and reproducible from the cached scripts.
