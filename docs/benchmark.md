# Internal benchmark

This note is the technical record behind the model choice for the PyQt app. It is
not a product feature. The benchmark is frozen so that model comparisons stay honest
while the app is being built.

The primary benchmark is the frozen internal balanced holdout: 2,288 test images,
4,819 boxes, 453 empty scenes and roughly 1,200 boxes per class. The required
200-photo submission set and the organisers' 100-photo set are secondary checks;
their sample sizes are too small to select a model, and they never replace the
holdout numbers.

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
on white backgrounds can look similar without being copies. The current audit
(`annotations/holdout_audit.json`) reports zero file-name and group overlap, and a
minimum dHash distance of 10 across 44.8M comparisons between test and
train/val/dev.

## 4. Splits

```
train 13365 images 64206 boxes  apple 12727  banana 26815  orange 15161  pear  9503
val    4434 images 22875 boxes  apple  5201  banana 11123  orange  5622  pear  929
dev    1769 images  8280 boxes  apple  1471  banana  4284  orange  2241  pear  284
test   2288 images  4819 boxes  apple  1210  banana  1200  orange  1201  pear 1208
       (453 of these test images have no target fruit)
```

Total: **21,856 images**. The holdout was class-balanced by moving whole groups
from train to test until every class has at least 1,200 instances
(`datasets/fill_holdout.py`), so the test counts are 1,210 / 1,200 / 1,201 / 1,208.
No image or box was dropped; only the split assignment changed. `val` and `dev`
are group-aware slices of the non-pear640 train pool; pear640 keeps its own group
split. `dev` is reserved for ensemble weight fitting; the shipped fine-tune does
not use it. The threshold is tuned on `val_tune` (2,357 images, 6,146 boxes), which
is `val` without LVIS validation; LVIS validation is too banana-heavy to represent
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

Every class has ~1,200 test boxes. The balancing images came from train (whole
groups, dHash-safe), so the holdout stays disjoint from training.

## 5. Hard, empty and occluded views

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

`occluded.json` contains 121 test images where a target box overlaps another box
or a branch/leaf; it is report-only and never used for tuning.

None of these views influences threshold tuning.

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

Segmentation metrics (mask AP, mask IoU) are not defined here: the task, the
annotations and the models are box-based, with no masks to evaluate.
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
4. Evaluate overall plus the hard, empty and occluded views at that threshold.
5. Select ensemble members per class on `val_tune`; `dev` is reserved for weight
   fitting and is not used by the shipped model.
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
evaluated Apache 2.0 members. The OWLv2 adapter exists but was not run within the
overnight budget, so it has no leaderboard row.

RT-DETR-L was tried through Ultralytics 8.3.67 and produced wrong classes and
normalised boxes even on the standard bus image, so it is excluded until the
integration is fixed.

## 9. Results

Frozen balanced holdout, threshold tuned on `val_tune`. `_3` means the three COCO
classes (apple, banana, orange); `_4` means all four classes, pear included.
`rfdetr-m-ft` is the four-class RF-DETR-M fine-tune (see
[finetune.md](finetune.md)).

| Model | conf | mAP50 | mAP50:95 | P | R | F1 | IoU@TP | IoU@GT | ROC-AUC | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.570 | 0.603 | 0.452 | 0.559 | 0.601 | 0.561 | 0.890 | 0.534 | 0.912 | 0.445 |
| rfdetr-m-ft | 0.410 | 0.586 | 0.431 | 0.643 | 0.520 | 0.568 | 0.883 | 0.460 | 0.945 | 0.343 |
| ens_union | 0.560 | 0.585 | 0.436 | 0.519 | 0.620 | 0.562 | 0.895 | 0.555 | 0.866 | 0.453 |
| ens_best_plus_pear | 0.440 | 0.527 | 0.388 | 0.463 | 0.601 | 0.517 | 0.890 | 0.535 | 0.847 | 0.526 |
| rfdetr-m | 0.440 | 0.527 | 0.388 | 0.463 | 0.601 | 0.517 | 0.890 | 0.535 | 0.847 | 0.526 |
| rfdetr-s | 0.430 | 0.520 | 0.380 | 0.456 | 0.602 | 0.513 | 0.887 | 0.534 | 0.838 | 0.531 |
| dfine-m | 0.680 | 0.505 | 0.375 | 0.480 | 0.535 | 0.504 | 0.891 | 0.476 | 0.838 | 0.481 |
| grounding-dino-t | 0.390 | 0.503 | 0.389 | 0.435 | 0.603 | 0.494 | 0.899 | 0.542 | 0.790 | 0.612 |
| dfine-s | 0.620 | 0.496 | 0.370 | 0.446 | 0.577 | 0.497 | 0.890 | 0.514 | 0.812 | 0.539 |

| Model | mAP50_4 | mAP50:95_4 | Macro F1_4 | IoU@TP_4 | IoU@GT_4 | ROC-AUC_4 | Hard mAP50 | Empty FP/img | Pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 0.675 | 0.503 | 0.645 | 0.881 | 0.550 | 0.951 | 0.562 | 0.274 | 0.941 |
| ens_route | 0.452 | 0.339 | 0.421 | 0.667 | 0.401 | 0.867 | 0.596 | 0.788 | 0.000 |
| ens_union | 0.439 | 0.327 | 0.421 | 0.671 | 0.416 | 0.925 | 0.579 | 0.554 | 0.000 |
| ens_best_plus_pear | 0.395 | 0.291 | 0.388 | 0.888 | 0.401 | 0.912 | 0.512 | 0.702 | 0.000 |
| rfdetr-m | 0.395 | 0.291 | 0.388 | 0.667 | 0.401 | 0.914 | 0.512 | 0.678 | 0.000 |
| rfdetr-s | 0.390 | 0.285 | 0.384 | 0.665 | 0.401 | 0.914 | 0.507 | 0.717 | 0.000 |
| dfine-m | 0.379 | 0.281 | 0.378 | 0.668 | 0.357 | 0.899 | 0.482 | 0.709 | 0.000 |
| grounding-dino-t | 0.377 | 0.292 | 0.372 | 0.891 | 0.407 | 0.857 | 0.477 | 1.483 | 0.000 |
| dfine-s | 0.372 | 0.277 | 0.373 | 0.668 | 0.386 | 0.866 | 0.477 | 1.113 | 0.000 |

Two-stage pear rescue on the zero-shot detectors:

| Model | pear thr | mAP50_3 | mAP50_4 | Macro F1_4 | Pear AP50 | Pear F1 | Empty FP/img |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft+pearfix-emb | 0.500 | 0.559 | 0.647 | 0.635 | 0.908 | 0.877 | 0.274 |
| rfdetr-s+pearfix-emb | 0.700 | 0.550 | 0.501 | 0.541 | 0.354 | 0.529 | 0.717 |
| rfdetr-m+pearfix-emb | 0.650 | 0.555 | 0.498 | 0.539 | 0.329 | 0.511 | 0.678 |
| dfine-s+pearfix-emb | 0.850 | 0.522 | 0.474 | 0.523 | 0.330 | 0.509 | 1.113 |
| dfine-m+pearfix-emb | 0.700 | 0.530 | 0.473 | 0.521 | 0.300 | 0.483 | 0.709 |
| grounding-dino-t+pearfix-emb | 0.700 | 0.512 | 0.465 | 0.514 | 0.323 | 0.505 | 1.483 |

### Hard-label slice

The 298 hard test images (small, crowded, truncated or low-contrast objects) are
reported separately. The threshold is still the one tuned on `val_tune`, so this
is a held-out difficulty view, not a separately optimised benchmark. Full table:
`results/leaderboard_hard.csv`.

| Model | mAP50_3 | mAP50:95_3 | P_3 | R_3 | F1_3 | IoU@TP_3 | IoU@GT_3 | ROC-AUC_3 | MAE_3 | mAP50_4 | F1_4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.596 | 0.410 | 0.197 | 0.450 | 0.243 | 0.877 | 0.395 | 0.937 | 1.059 | 0.447 | 0.182 |
| ens_union | 0.579 | 0.392 | 0.157 | 0.447 | 0.223 | 0.882 | 0.395 | 0.768 | 1.299 | 0.434 | 0.168 |
| rfdetr-m-ft | 0.562 | 0.370 | 0.208 | 0.365 | 0.248 | 0.857 | 0.315 | 0.945 | 1.094 | 0.657 | 0.353 |
| rfdetr-m+pearfix-emb | 0.550 | 0.379 | 0.164 | 0.448 | 0.230 | 0.886 | 0.397 | 0.863 | 1.129 | 0.500 | 0.280 |
| rfdetr-s+pearfix-emb | 0.547 | 0.372 | 0.162 | 0.456 | 0.229 | 0.881 | 0.403 | 0.886 | 1.133 | 0.504 | 0.285 |
| rfdetr-m-ft+pearfix-emb | 0.537 | 0.352 | 0.194 | 0.357 | 0.235 | 0.857 | 0.309 | 0.878 | 1.128 | 0.631 | 0.346 |
| dfine-s+pearfix-emb | 0.525 | 0.371 | 0.154 | 0.422 | 0.216 | 0.887 | 0.375 | 0.896 | 1.109 | 0.484 | 0.275 |
| dfine-m+pearfix-emb | 0.521 | 0.359 | 0.162 | 0.376 | 0.210 | 0.880 | 0.330 | 0.893 | 1.183 | 0.468 | 0.258 |
| rfdetr-m | 0.512 | 0.351 | 0.140 | 0.448 | 0.207 | 0.886 | 0.397 | 0.724 | 1.477 | 0.384 | 0.155 |
| rfdetr-s | 0.507 | 0.343 | 0.138 | 0.458 | 0.205 | 0.881 | 0.404 | 0.708 | 1.512 | 0.380 | 0.154 |
| grounding-dino-t+pearfix-emb | 0.491 | 0.366 | 0.147 | 0.456 | 0.216 | 0.896 | 0.408 | 0.793 | 1.224 | 0.447 | 0.261 |
| dfine-m | 0.482 | 0.329 | 0.135 | 0.376 | 0.190 | 0.880 | 0.331 | 0.741 | 1.509 | 0.361 | 0.142 |
| dfine-s | 0.477 | 0.335 | 0.132 | 0.423 | 0.195 | 0.887 | 0.376 | 0.730 | 1.500 | 0.358 | 0.146 |
| grounding-dino-t | 0.477 | 0.356 | 0.130 | 0.460 | 0.199 | 0.896 | 0.412 | 0.674 | 1.545 | 0.358 | 0.150 |

### Empty-scene slice

The 453 test images with no target fruit. `FP total` is the number of boxes above
threshold; `FP/img` and `FP rate` are the product-facing numbers; the per-class
breakdown shows whether a model is confused by a particular fruit. Full table:
`results/leaderboard_empty.csv`.

| Model | Images | FP total | FP/img | FP rate | Images with FP | apple | banana | orange | pear | mean max score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 453 | 124 | 0.274 | 0.071 | 32 | 37 | 27 | 30 | 30 | 0.077 |
| ens_union | 453 | 251 | 0.554 | 0.166 | 75 | 83 | 24 | 144 | 0 | 0.276 |
| rfdetr-m | 453 | 307 | 0.678 | 0.194 | 88 | 104 | 24 | 179 | 0 | 0.246 |
| dfine-m | 453 | 321 | 0.709 | 0.269 | 122 | 121 | 33 | 167 | 0 | 0.404 |
| rfdetr-s | 453 | 325 | 0.717 | 0.199 | 90 | 113 | 19 | 193 | 0 | 0.248 |
| ens_route | 453 | 357 | 0.788 | 0.236 | 107 | 22 | 56 | 279 | 0 | 0.334 |
| dfine-s | 453 | 504 | 1.113 | 0.342 | 155 | 206 | 59 | 239 | 0 | 0.452 |
| grounding-dino-t | 453 | 672 | 1.483 | 0.329 | 149 | 223 | 44 | 387 | 18 | 0.257 |

### Per-class F1 and AP50 by model

| Model | apple F1 | banana F1 | orange F1 | pear F1 | apple AP50 | banana AP50 | orange AP50 | pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 0.679 | 0.609 | 0.416 | 0.877 | 0.719 | 0.614 | 0.424 | 0.941 |
| ens_route | 0.657 | 0.575 | 0.451 | 0 | 0.719 | 0.621 | 0.468 | 0 |
| ens_union | 0.566 | 0.649 | 0.470 | 0 | 0.608 | 0.683 | 0.464 | 0 |
| rfdetr-m | 0.499 | 0.599 | 0.453 | 0 | 0.531 | 0.618 | 0.432 | 0 |
| rfdetr-s | 0.487 | 0.605 | 0.446 | 0 | 0.513 | 0.618 | 0.430 | 0 |
| dfine-m | 0.415 | 0.618 | 0.479 | 0 | 0.426 | 0.621 | 0.468 | 0 |
| grounding-dino-t | 0.504 | 0.590 | 0.388 | 0.005 | 0.610 | 0.593 | 0.304 | 0 |
| dfine-s | 0.454 | 0.581 | 0.456 | 0 | 0.453 | 0.594 | 0.441 | 0 |

## 10. Ensembles

Three offline ensembles are kept in the leaderboard:

- `ens_route`: per-class router, best member per class by per-class F1 on
  `val_tune`; post-process rows (`+pearfix-emb`, `+boxverifier`) are valid
  members;
- `ens_union`: union of the strongest base models + class-wise NMS at IoU 0.50;
- `ens_best_plus_pear`: best base model for apple/banana/orange, best
  pear-capable member for pear.

The route ensemble wins the three-class AP because it can pick a different model
per class, but one shared confidence threshold destroys pear. It is an upper
bound on routing, not the product model. The weighted ensemble was dropped from
the shipping table: its coordinate-ascent search did not beat the fine-tune.

## 11. What the numbers mean

The four-class fine-tune is the winner on every four-class and robustness view:
0.675 mAP50_4 / 0.645 macro F1_4 overall, 0.657 mAP50_4 on the hard slice, and
0.524 mAP50_4 under occlusion. Pear AP50 moves from 0 (closed-set zero-shot) or
0.35 (two-stage pearfix) to 0.94. It also cuts empty-scene false positives from
0.72 to 0.27 per image.

Orange is the remaining weak class (F1 0.416, AP50 0.424); it is the
smallest-object class in the holdout and the main source of empty-scene false
positives. Banana, apple and pear are all above 0.60 AP50. Per-class confidence
thresholds would add +0.012 macro F1_4 but break the single-threshold protocol,
so they are a product option rather than a reported number.

## 12. Known limitations

- The test set is 2,288 images / 4,819 boxes. It is large enough to rank these
  models, but it is still not the organisers' hidden set; a model can win here
  and lose there.
- Public data is not the organisers' data. A model can win here and lose on their
  photos because of lighting, background or capture device.
- `rfdetr-m-ft` was trained on 4,200 images from the expanded public pool, not on
  the 200-photo submission set. The submission set is still available for a
  final adaptation run.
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
python leaderboard/run.py
# four-class fine-tune (GPU; see docs/finetune.md)
python datasets/hard_mining.py
python datasets/build_finetune.py
python datasets/build_finetune_subset.py
python train/finetune_rfdetr.py --data data/finetune_sub/data.yaml \
    --epochs 4 --batch-size 2 --grad-accum 2 --img-size 512 \
    --name fruit-rfdetr-m-v2
python leaderboard/run.py --models rfdetr-m-ft
# derived tables, slices, occluded view, tests
powershell -ExecutionPolicy Bypass -File train/rebuild_results.ps1
```

`leaderboard/run.py` writes `results/leaderboard.csv`, one JSON per model with
per-class metrics, and cached raw boxes under `results/preds/`. The cache is
gitignored; the CSV and per-model JSONs are committed as the final result.
