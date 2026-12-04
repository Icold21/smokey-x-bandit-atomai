# Internal benchmark

This note is the technical record behind the model choice for the PyQt app. It is
not a product feature. The benchmark is frozen so that model comparisons stay honest
while the app is being built.

## 1. Target

Four classes: apple, banana, orange, pear. Category ids are fixed at 0, 1, 2, 3 in
every annotation file.

The organisers' hidden set is 100 photos, 20 without fruit, with at least 50
instances per class. Reported metrics are mAP50, mAP50:95, per-class precision,
recall and F1, macro F1 over four classes, and mean absolute count error. The
working IoU is 0.50; the confidence threshold is chosen on our own validation part
and frozen before the hidden set is opened.

The practical limit is a 6 GB laptop GPU. A model that wins by 0.3 mAP but cannot
run in the app is not useful. Latency is recorded for context, not used as a
selection criterion.

## 2. Why a custom benchmark

COCO has apple, banana and orange, but no pear. This splits the candidates:

- closed-set COCO detectors (YOLO11, RF-DETR, D-FINE, RT-DETR) output three classes
  zero-shot and need fine-tuning to add pear;
- open-vocabulary detectors (YOLO-World, Grounding DINO, OWLv2) accept the four
  class names as prompts and need no training, but usually lose box quality.

The leaderboard therefore reports a common three-class score for every model and a
four-class score for all models. A closed model's four-class score includes a zero
pear head; that is deliberate, because the task is four-class.

## 3. Data sources

| Source | Classes used | Licence | Role |
| --- | --- | --- | --- |
| mbkinaci / Fruit Images for Object Detection | apple, banana, orange | CC0 | starter-style photos, official train/test |
| gtekx9 / Fruit Object Detection | apple, pear | MIT | market and tabletop scenes |
| pear640 | pear | CC BY 4.0 | orchard pears, capture-group split |
| itsmeaman03 / Fruit Detection YOLO | apple, banana, orange | Apache 2.0 | single-fruit photos, YOLO boxes |
| afsananadia / Fruits Images Dataset | apple, banana, orange | CC0 | simple photos; other fruits as negatives |
| lakshaytyagi01 / Fruit Detection Dataset | apple, banana, orange | CC0 | 6-fruit YOLO set; other fruits as negatives |
| henningheyen / LVIS Fruits and Vegetables | apple, banana, orange, pear | MIT annotations; LVIS images CC BY 4.0 | large mixed-fruit detection set |
| COCO val2017 | apple, banana, orange | CC BY 4.0 annotations | optional extra slice |

**Ownership:** no current image or box is ours. All images and original annotations
come from the public sources above. The team built the selection, remapping, split,
hard/empty views and evaluation. Exact per-source attribution is in
`docs/data_provenance.md`; organiser wording rules are in `docs/organizer_notes.md`.

Build rules:

- one COCO-style annotation file per split; category ids 0 apple, 1 banana,
  2 orange, 3 pear;
- `itsmeaman03` keeps only images whose labels are a subset of
  apple/banana/orange. Other fruits are dropped rather than left as unlabeled
  false negatives;
- `afsananadia` uses the file name as the label. Apple/banana/orange get boxes;
  grapes, guava, hog plum, jackfruit, litchi, mango and papaya become negative
  scenes;
- `lakshaytyagi01` and `lvis_fruits` keep target-only images with boxes; images
  with only other fruits become negatives; mixed target/other images are dropped
  because unlabeled target fruit would become false negatives;
- `gtekx9` keeps only images whose labels are a subset of apple/pear. Tangerines
  and lemons are not silently mapped to orange;
- `pear640` is split by capture group (`DSC_*`), not by frame;
- the team's own photos go to `data/raw/own/images` and `labels` and become part of
  train, never part of the frozen test;
- COCO val2017 is optional because the official mirror was throttled during the
  build.

### Duplicate policy

Public fruit datasets overlap: the same stock photo can appear in another source's
train split. A naive "drop duplicate test images" rule silently shrinks the
benchmark and can remove whole classes. The build therefore keeps the frozen test
image and drops the duplicate in train/val/dev.

The check is a 256-bit dHash at distance 8. It is deliberately low: product photos
on white backgrounds can look similar without being copies. The current build keeps
1,264/1,276 candidate test images and removes 245 train/val copies.

## 4. Splits

```
train 13365 images 64206 boxes  apple 12727  banana 26815  orange 15161  pear  9503
val    4434 images 22875 boxes  apple  5201  banana 11123  orange  5622  pear  929
dev    1769 images  8280 boxes  apple  1471  banana  4284  orange  2241  pear  284
test   2288 images  4819 boxes  apple  1210  banana  1200  orange  1201  pear 1208
       +453 negative test images
```

Total: **21,856 images**. The holdout was class-balanced by moving whole groups
from train to test until every class has at least 1,200 instances
(`datasets/fill_holdout.py`), so the test counts are 1,210 / 1,200 / 1,201 / 1,208.
No image or box was dropped; only the split assignment changed. `val` and `dev`
are group-aware slices of the non-pear640 train pool; pear640 keeps its own group
split. `dev` is used only for ensemble
weights. The threshold is tuned on `val_tune` (2,357 images, 6,146 boxes), which is
`val` without LVIS validation; LVIS validation is too banana-heavy to represent
the balanced test set.

Test composition by source:

| Source | Images | Apple | Banana | Orange | Pear |
| --- | ---: | ---: | ---: | ---: | ---: |
| mbkinaci | 62 | 37 | 44 | 46 | 0 |
| gtekx9 | 367 | 715 | 0 | 0 | 751 |
| pear640 | 70 | 0 | 0 | 0 | 452 |
| itsmeaman03 | 49 | 27 | 44 | 28 | 0 |
| afsananadia | 128 | 8 | 32 | 32 | 0 |
| lakshaytyagi01 | 907 | 411 | 505 | 642 | 0 |
| lvis_fruits | 585 | 12 | 575 | 453 | 5 |
| gtekx9-negative | 120 | 0 | 0 | 0 | 0 |
| **total** | **2288** | **1210** | **1200** | **1201** | **1208** |

Every class now has ~1,200 test boxes, up from 276 banana / 597 orange in the
previous 1,264-image holdout. The balancing images came from train (whole groups,
dHash-safe), so the holdout is still disjoint from training.

## 5. Hard and empty views

`hard.json` is a heuristic slice of 298 test images. An image is hard when at least
two of these hold:

- small object: area under 2% of the image or short side under 24 px;
- crowded: five or more instances;
- border-truncated: a box touches the image border;
- low brightness/contrast: mean under 70 or standard deviation under 25.

`empty.json` contains 453 test images with no apple/banana/orange/pear annotation.
Most are gtekx9, lakshaytyagi01, afsananadia and LVIS frames with other fruits, so
they are hard negatives, not blank walls. This measures the false-positive rate that
matters for the 20 empty photos in the organisers' set.

Neither view influences threshold tuning.

## 6. Metrics

All box metrics come from pycocotools or from a matching pass at IoU 0.50.

- `mAP50`: COCO AP at IoU 0.50, threshold-free.
- `mAP50_95`: COCO AP averaged over IoU 0.50..0.95.
- `AP75`, `AP90`: AP at IoU 0.75 and 0.90. These show how much performance depends
  on tight boxes; a large drop means the boxes are loose or unstable.
- `precision`, `recall`, `F1`: computed at one confidence threshold and IoU 0.50.
  A prediction on an image with no GT of that class counts as a false positive.
- `macro F1`: average of per-class F1. The four-class version is the task metric;
  the three-class version is the fair comparison for closed-set models.
- `IoU@TP`: average IoU of true-positive matches at IoU 0.50. This is box quality
  for the objects that were found; it is not a replacement for AP.
- `IoU@GT`: matched IoU mass divided by all GT boxes, so a miss contributes zero.
  This combines box quality and recall and is the harsher IoU number.
- `MAE`: count error per class, then averaged over classes. This is the organiser
  definition; it is not the total number of fruits per image.
- `ROC-AUC`: image-level presence detection. The score is the maximum confidence on
  the image; positive means at least one target-class GT box. It is threshold-free
  and directly measures empty/other-fruit ranking.
- `empty_fp_per_image`: boxes above threshold on an empty scene, divided by the
  number of empty images.
- `empty_fp_rate`: fraction of empty images with at least one box above threshold.

Precision and recall are per class, at the frozen confidence and IoU 0.50:

- TP: predicted box matched to an unmatched GT box of the same class at IoU >= 0.50;
- FP: prediction with no such GT box; boxes on empty scenes are all FP;
- FN: GT box left unmatched.

```
P = TP / (TP + FP)      R = TP / (TP + FN)      F1 = 2PR / (P + R)
```

`macro F1` is the unweighted mean over the requested classes. `GT` is ground truth,
the reference annotation. `IoU@TP` is the mean IoU of matched boxes.
`IoU@GT` is the sum of those IoUs divided by the total number of GT boxes, so a
miss contributes zero. With two GT pears, one found at IoU 0.90 and one missed:
`IoU@TP = 0.90`, `IoU@GT = 0.45`. `IoU@GT` is therefore always lower and mixes
localisation quality with recall.

## 7. Protocol

1. Run every model once on `val_tune`, `test` and `dev` at confidence floor 0.01
   and cache raw boxes. Full `val` is not needed for tuning.
2. Tune one global confidence threshold on `val_tune` by macro F1. `val_tune` is
   `val` without the LVIS validation slice: LVIS validation is extremely
   banana-heavy and otherwise pulls the global threshold to 0.02, which destroys
   empty-scene precision.
3. Freeze the threshold and apply it to `test` once.
4. Evaluate overall, hard and empty views at that threshold.
5. Fit ensemble weights on `dev` only, then tune the ensemble threshold on
   `val_tune`.
6. Never tune on `test`.

Each adapter keeps its native preprocessing. Forcing a shared resize would measure
the harness, not the model. Grounding DINO and OWLv2 keep their native text
prompt/query handling.

The primary ranking metric is `mAP50_3` on apple/banana/orange. `mAP50_4`,
`macro_f1_4` and `pear_AP50` are reported for every model; closed-set models get a
zero pear head.

## 8. Candidates

| Model | Why it is here | Licence |
| --- | --- | --- |
| RF-DETR-S/M | current SOTA real-time detector, strong RF100-VL transfer | Apache 2.0 |
| D-FINE-S/M | strong real-time detector, clean COCO numbers | Apache 2.0 |
| Grounding DINO Tiny | open-vocabulary, good zero-shot boxes | Apache 2.0 |
| OWLv2 Base | open-vocabulary ViT, different failure modes | Apache 2.0 |

YOLO11m and YOLO-World-L are benchmark-only: their AGPL/GPL-family licence does
not allow redistribution inside a closed product. They are excluded from
`leaderboard.csv` and from every shipping table; ensembles are built only from the
Apache 2.0 models above.

RT-DETR-L was tried through Ultralytics 8.3.67 and produced wrong classes and
normalised boxes even on the standard bus image, so it is excluded until the
integration is fixed.

## 9. Results

Overall frozen test, threshold tuned on `val_tune`. `_3` means the three COCO classes
(apple, banana, orange); `_4` means all four classes, pear included:

| Model | conf | mAP50 | mAP50:95 | P | R | F1 | IoU@TP | IoU@GT | ROC-AUC | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.550 | 0.544 | 0.363 | 0.478 | 0.708 | 0.487 | 0.826 | 0.595 | 0.811 | 1.439 |
| ens_weighted | 0.940 | 0.541 | 0.355 | 0.542 | 0.486 | 0.503 | 0.830 | 0.407 | 0.914 | 0.873 |
| grounding-dino-t | 0.580 | 0.518 | 0.363 | 0.499 | 0.529 | 0.467 | 0.843 | 0.454 | 0.880 | 1.032 |
| ens_best_plus_pear | 0.580 | 0.518 | 0.363 | 0.499 | 0.529 | 0.467 | 0.843 | 0.454 | 0.880 | 1.032 |
| ens_union | 0.630 | 0.489 | 0.316 | 0.455 | 0.690 | 0.494 | 0.829 | 0.585 | 0.871 | 1.289 |
| rfdetr-m | 0.560 | 0.479 | 0.301 | 0.457 | 0.622 | 0.468 | 0.824 | 0.521 | 0.869 | 1.400 |
| rfdetr-s | 0.460 | 0.461 | 0.295 | 0.393 | 0.694 | 0.448 | 0.827 | 0.583 | 0.853 | 1.758 |
| yoloworld-l | 0.700 | 0.453 | 0.296 | 0.497 | 0.535 | 0.454 | 0.830 | 0.455 | 0.857 | 1.127 |
| dfine-m | 0.870 | 0.446 | 0.292 | 0.489 | 0.441 | 0.418 | 0.842 | 0.369 | 0.852 | 1.260 |
| yolo11m | 0.530 | 0.428 | 0.269 | 0.392 | 0.587 | 0.415 | 0.816 | 0.485 | 0.848 | 1.496 |
| dfine-s | 0.850 | 0.400 | 0.268 | 0.481 | 0.357 | 0.371 | 0.829 | 0.297 | 0.844 | 1.215 |

| Model | mAP50_4 | mAP50:95_4 | Macro F1_4 | IoU@TP_4 | IoU@GT_4 | ROC-AUC_4 | Hard mAP50 | Empty FP/img | Pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.410 | 0.273 | 0.366 | 0.619 | 0.446 | 0.731 | 0.590 | 1.381 | 0.009 |
| ens_weighted | 0.408 | 0.267 | 0.378 | 0.623 | 0.305 | 0.834 | 0.527 | 0.324 | 0.009 |
| grounding-dino-t | 0.389 | 0.272 | 0.350 | 0.632 | 0.341 | 0.818 | 0.543 | 0.648 | 0.001 |
| ens_best_plus_pear | 0.391 | 0.273 | 0.350 | 0.632 | 0.341 | 0.814 | 0.543 | 0.659 | 0.009 |
| ens_union | 0.369 | 0.239 | 0.371 | 0.622 | 0.439 | 0.878 | 0.491 | 0.835 | 0.009 |
| rfdetr-m | 0.359 | 0.226 | 0.351 | 0.618 | 0.391 | 0.864 | 0.446 | 0.710 | 0 |
| rfdetr-s | 0.346 | 0.221 | 0.336 | 0.620 | 0.437 | 0.864 | 0.459 | 1.142 | 0 |
| yoloworld-l | 0.342 | 0.223 | 0.340 | 0.623 | 0.341 | 0.822 | 0.581 | 0.631 | 0.009 |
| dfine-m | 0.335 | 0.219 | 0.313 | 0.632 | 0.277 | 0.845 | 0.474 | 0.312 | 0 |
| yolo11m | 0.321 | 0.202 | 0.311 | 0.612 | 0.364 | 0.800 | 0.483 | 1.227 | 0 |
| dfine-s | 0.300 | 0.201 | 0.278 | 0.622 | 0.223 | 0.811 | 0.453 | 0.358 | 0 |

### Hard-label slice

121 test images with small, crowded, truncated or low-contrast objects. The
threshold is still the one tuned on `val_tune`, so this is a held-out
difficulty view, not a separately optimised benchmark. Full table:
`results/leaderboard_hard.csv`.

| Model | mAP50_3 | mAP50:95_3 | P_3 | R_3 | F1_3 | IoU@TP_3 | IoU@GT_3 | ROC-AUC_3 | MAE_3 | mAP50_4 | F1_4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.590 | 0.442 | 0.139 | 0.718 | 0.182 | 0.869 | 0.625 | 0.807 | 2.455 | 0.453 | 0.137 |
| yoloworld-l | 0.581 | 0.439 | 0.128 | 0.515 | 0.155 | 0.888 | 0.458 | 0.899 | 2.413 | 0.447 | 0.117 |
| ens_best_plus_pear | 0.543 | 0.401 | 0.136 | 0.355 | 0.166 | 0.578 | 0.309 | 0.878 | 2.116 | 0.418 | 0.125 |
| grounding-dino-t | 0.543 | 0.401 | 0.136 | 0.355 | 0.166 | 0.578 | 0.309 | 0.878 | 2.116 | 0.410 | 0.125 |
| ens_weighted | 0.527 | 0.387 | 0.129 | 0.325 | 0.148 | 0.581 | 0.283 | 0.927 | 2.347 | 0.406 | 0.111 |
| ens_union | 0.491 | 0.367 | 0.118 | 0.659 | 0.169 | 0.886 | 0.587 | 0.835 | 2.612 | 0.379 | 0.127 |
| yolo11m | 0.483 | 0.352 | 0.096 | 0.633 | 0.127 | 0.871 | 0.549 | 0.858 | 3.256 | 0.362 | 0.095 |
| dfine-m | 0.474 | 0.348 | 0.055 | 0.298 | 0.058 | 0.886 | 0.260 | 0.723 | 3.752 | 0.355 | 0.043 |
| rfdetr-s | 0.459 | 0.341 | 0.093 | 0.700 | 0.139 | 0.867 | 0.607 | 0.802 | 3.992 | 0.344 | 0.104 |
| dfine-s | 0.453 | 0.332 | 0.079 | 0.219 | 0.074 | 0.585 | 0.188 | 0.805 | 3.595 | 0.340 | 0.055 |
| rfdetr-m | 0.446 | 0.323 | 0.104 | 0.626 | 0.143 | 0.872 | 0.547 | 0.824 | 3.331 | 0.334 | 0.108 |

### Empty-scene slice

453 test images with no target fruit. `FP total` is the number of boxes above
threshold; `FP/img` and `FP rate` are the product-facing numbers; the per-class
breakdown shows whether a model is confused by a particular fruit. Full table:
`results/leaderboard_empty.csv`.

| Model | Images | FP total | FP/img | FP rate | Images with FP | apple | banana | orange | pear | mean max score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dfine-m | 176 | 55 | 0.312 | 0.170 | 30 | 3 | 3 | 49 | 0 | 0.524 |
| ens_weighted | 176 | 57 | 0.324 | 0.125 | 22 | 18 | 6 | 31 | 2 | 0.602 |
| dfine-s | 176 | 63 | 0.358 | 0.182 | 32 | 12 | 6 | 45 | 0 | 0.570 |
| yoloworld-l | 176 | 111 | 0.631 | 0.227 | 40 | 21 | 1 | 89 | 0 | 0.373 |
| grounding-dino-t | 176 | 114 | 0.648 | 0.165 | 29 | 28 | 2 | 84 | 0 | 0.382 |
| ens_best_plus_pear | 176 | 116 | 0.659 | 0.176 | 31 | 28 | 2 | 84 | 2 | 0.371 |
| rfdetr-m | 176 | 125 | 0.710 | 0.239 | 42 | 29 | 1 | 95 | 0 | 0.332 |
| ens_union | 176 | 147 | 0.835 | 0.250 | 44 | 40 | 1 | 104 | 2 | 0.459 |
| rfdetr-s | 176 | 201 | 1.142 | 0.307 | 54 | 54 | 2 | 145 | 0 | 0.337 |
| yolo11m | 176 | 216 | 1.227 | 0.409 | 72 | 66 | 10 | 140 | 0 | 0.376 |
| ens_route | 176 | 243 | 1.381 | 0.347 | 61 | 36 | 0 | 204 | 3 | 0.457 |

### Per-class detail

Best single model by common mAP50: `grounding-dino-t`.

| Class | P | R | F1 | TP | FP | FN | GT | IoU@TP | IoU@GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| apple | 0.742 | 0.668 | 0.703 | 524 | 182 | 261 | 785 | 0.905 | 0.604 |
| banana | 0.551 | 0.303 | 0.391 | 27 | 22 | 62 | 89 | 0.772 | 0.234 |
| orange | 0.203 | 0.615 | 0.306 | 48 | 188 | 30 | 78 | 0.853 | 0.525 |
| pear | 0.000 | 0.000 | 0.000 | 0 | 1 | 1044 | 1044 | 0.000 | 0.000 |

### Per-class F1 and AP50 by model

| Model | apple F1 | banana F1 | orange F1 | pear F1 | apple AP50 | banana AP50 | orange AP50 | pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.709 | 0.526 | 0.227 | 0 | 0.788 | 0.447 | 0.396 | 0.009 |
| ens_weighted | 0.682 | 0.497 | 0.332 | 0 | 0.778 | 0.459 | 0.387 | 0.009 |
| grounding-dino-t | 0.703 | 0.391 | 0.306 | 0 | 0.788 | 0.399 | 0.367 | 0.001 |
| ens_best_plus_pear | 0.703 | 0.391 | 0.306 | 0 | 0.788 | 0.399 | 0.367 | 0.009 |
| ens_union | 0.668 | 0.490 | 0.324 | 0 | 0.696 | 0.449 | 0.323 | 0.009 |
| rfdetr-m | 0.575 | 0.497 | 0.332 | 0 | 0.630 | 0.486 | 0.320 | 0 |
| rfdetr-s | 0.559 | 0.509 | 0.275 | 0 | 0.607 | 0.447 | 0.329 | 0 |
| yoloworld-l | 0.654 | 0.414 | 0.293 | 0 | 0.721 | 0.393 | 0.246 | 0.009 |
| dfine-m | 0.355 | 0.494 | 0.405 | 0 | 0.491 | 0.451 | 0.396 | 0 |
| yolo11m | 0.543 | 0.443 | 0.258 | 0 | 0.594 | 0.419 | 0.270 | 0 |
| dfine-s | 0.402 | 0.365 | 0.347 | 0 | 0.537 | 0.323 | 0.339 | 0 |

## 10. Ensembles

Four offline ensembles are kept in the same leaderboard:

- `ens_route`: per-class router, best model per class by per-class F1;
- `ens_union`: union of the strongest three-class models + NMS at IoU 0.50;
- `ens_best_plus_pear`: best three-class model for apple/banana/orange, best
  open-vocabulary model for pear;
- `ens_weighted`: one weight per (model, class), fitted on `dev` by coordinate
  ascent on AP50, then merged with weighted scores and class-wise NMS.

`ens_weighted` is the only ensemble that fits anything on a separate set. The
weights are coarse (eight grid values, two passes) and `dev` is small, so the result
is a candidate, not a guarantee.

| Model | apple | banana | orange | pear |
| --- | --- | --- | --- | --- |
| yolo11m | 1.00 | 1.50 | 0.00 | 0.00 |
| rfdetr-s | 1.00 | 0.00 | 1.00 | 0.00 |
| rfdetr-m | 0.00 | 1.00 | 0.00 | 0.00 |
| dfine-s | 0.25 | 0.25 | 0.00 | 0.00 |
| dfine-m | 0.00 | 0.00 | 0.00 | 0.00 |
| yoloworld-l | 0.75 | 0.00 | 0.00 | 1.50 |
| grounding-dino-t | 1.50 | 0.75 | 1.50 | 0.25 |

## 11. What the numbers mean

Grounding DINO-T is the strongest single model on the common classes
(mAP50 0.518) and on the hard-label slice (0.543), but it is the most
false-positive-prone on empty scenes (0.648 FP/img) and still has no usable pear.
RF-DETR-M is the best closed-set model (0.479 mAP50, 0.446 hard); its four-class
macro F1 (0.351) is close to Grounding DINO (0.350) because its precision on the
common classes is better. YOLO-World-L wins the hard-label slice (0.581 mAP50,
0.447 four-class) but is weaker overall and fires on other fruits. D-FINE-M is the
cleanest on empty scenes (0.312 FP/img) at the cost of recall.

`ens_route` has the highest mAP50_3 (0.544) and hard mAP (0.590), but it is much
noisier on empty scenes (1.381 FP/img) and its macro F1_3 is lower (0.487). The
weighted ensemble is the better product compromise: 0.541 mAP50_3, 0.503 macro
F1_3, 0.408 mAP50_4, 0.378 macro F1_4, 0.914 ROC-AUC_3 and 0.324 empty FP/img. It
does not fix pear (AP50 0.009, F1 0) and loses slightly on the hard slice (0.527 vs
0.543 for Grounding DINO). If the product optimises mAP only, `ens_route` is
slightly ahead; if it also cares about false positives and F1, `ens_weighted` is
the better candidate.

Hard F1 is low for every model because the global threshold is tuned on the full
`val` split; hard mAP is the threshold-free number to compare. The empty table shows
orange is the main false-positive class for closed models, while open-vocabulary
models spread errors across apple and orange. Pear remains the blocker: no
zero-shot model gets usable pear AP/F1, so the next step is a pear-specific
fine-tune or dedicated detector, not a full four-class retrain by default. The
separate diagnosis in [pear_analysis.md](pear_analysis.md) shows that the pear
labels are correct and that the boxes are mostly found, but classified as apple.

## 12. Known limitations

- The test set is 1,264 images. It is large enough to rank these models, but it is
  still not the organisers' hidden set; a model can win here and lose there.
- Public data is not the organisers' data. A model can win here and lose on their
  100 photos because of lighting, background or capture device.
- The 200-photo submission set can be public photos with attribution, so a personal
  shoot is optional. The still-open part is the fine-tuning run on that set; the
  current benchmark is still zero-shot only.
- Pear zero-shot is effectively unusable. The code keeps the pear branch because it
  documents the gap, not because it is a product option.
- The empty slice is mostly other fruits, not blank walls. A model that fires on a
  mango may still be fine on a white table, and vice versa.
- Latency is measured on the available 6 GB GPU and is not comparable across
  machines. It is recorded for context only.

## 13. Reproduce

```bash
pip install -r requirements.txt
python datasets/download.py
python datasets/build.py --dedup-dist 8
python datasets/fill_holdout.py --quota 1200
python datasets/holdout_audit.py
python datasets/build_submission.py
python datasets/export_yolo.py
python leaderboard/run.py
python leaderboard/ensembles.py
python leaderboard/ensemble_tune.py
python leaderboard/slices.py
python leaderboard/pear_analysis.py
python -m pytest tests -q
```

`leaderboard/run.py` writes `results/leaderboard.csv`, one JSON per model with
per-class metrics, and cached raw boxes under `results/preds/`. The cache is
gitignored; the CSV and per-model JSONs are committed as the final result.
