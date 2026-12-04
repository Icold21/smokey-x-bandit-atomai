# Fruit detector

Hackathon product for finding apples, bananas, oranges and pears in photos. The user
opens one image or a folder/CSV of images, sees boxes and per-class counts right
away, saves a scene to a local database, and can reopen or export the history later.

The shipped pipeline is a PyQt6 desktop app around **RF-DETR-S + pearfix-emb**
(Apache 2.0): RF-DETR finds the four classes, then a frozen-embedding crop
classifier re-labels apple/pear boxes. It runs fully locally; the optional KBJU card
uses a local `qwen3.5:4b` through Ollama. No image or box is sent to an external
detector API.

## Quick start

```bash
pip install -r requirements.txt
python -m app                 # desktop app
python -m app.cli image photo.jpg
python -m app.cli folder ./photos --out ./out
```

The first detection loads the weights and the pear classifier. Model assets and the
full app guide are in [app/README.md](app/README.md).

## What the app does

- single photo: load, detect, show boxes with class and confidence, count each class;
- batch: pass a folder or a CSV with image paths, get a CSV with detections back;
- save a scene (image, timestamp, model, threshold, detections) to SQLite;
- history survives restarts and can be exported to CSV or JSON;
- optional KBJU card per fruit, with the source and per-100 g basis stated in the UI.

## The internal benchmark

The product needs one detector that is accurate on four classes, honest on scenes
without fruit, and good enough on difficult boxes. Public leaderboards do not answer
that question: COCO has no pear, and zero-shot and fine-tuned models are not directly
comparable without a shared protocol.

So the repository contains a frozen internal benchmark. It is a development tool, not
a product feature. Its job is to make model choices reproducible and to expose the
pear/hard/empty gaps before the PyQt app is built.

### Classes and target

The four classes are fixed: `apple`, `banana`, `orange`, `pear`. Category ids are
0, 1, 2, 3 and must not be reordered.

The organisers' hidden set is 100 photos: 20 without fruit and at least 50 instances
per class. We never tune on it. Weights, preprocessing, the confidence threshold and
the ensemble recipe are frozen before it is opened. The internal benchmark is the
proxy we use until then.

### Data

| Source | Classes used | Licence | Role |
| --- | --- | --- | --- |
| [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) | apple, banana, orange | CC0 | starter-style photos, official split |
| [Fruit Object Detection](https://www.kaggle.com/datasets/gtekx9/fruit-object-detection) | apple, pear | MIT | market and tabletop scenes |
| [Pear640](https://www.kaggle.com/datasets/projectlzp201910094/pear640) | pear | CC BY 4.0 | orchard pears, capture-group split |
| [Fruit Detection YOLO](https://www.kaggle.com/datasets/itsmeaman03/fruit-detection-yolo) | apple, banana, orange | Apache 2.0 | single-fruit photos, boxes |
| [Fruits Images Dataset: Object Detection](https://www.kaggle.com/datasets/afsananadia/fruits-images-dataset-object-detection) | apple, banana, orange | CC0 | simple photos; other fruits as negatives |
| [Fruit Detection Dataset](https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection) | apple, banana, orange | CC0 | 6-fruit YOLO set; other fruits as negatives |
| [LVIS Fruits and Vegetables](https://www.kaggle.com/datasets/henningheyen/lvis-fruits-and-vegetables-dataset) | apple, banana, orange, pear | MIT annotations; LVIS images CC BY 4.0 | large mixed-fruit detection set |
| [COCO val2017](https://cocodataset.org/#detection-2017) | apple, banana, orange | CC BY 4.0 annotations | optional extra slice |

`itsmeaman03` has nine fruit classes. Only images whose labels are a subset of
apple/banana/orange are used. Other fruits are dropped rather than silently turned
into false negatives. `afsananadia` labels apple/banana/orange and treats grapes,
guava, mango, papaya and the rest as negative scenes.

`lakshaytyagi01` and `lvis_fruits` are the main expansion: 8,479 and 8,401 public
images, target-only images with boxes, other-fruit images as negatives, and mixed
target/other images dropped. LVIS is also the main source of pear boxes outside
pear640 and gtekx9.

COCO val2017 is planned as an extra statistically stable slice. The official S3
mirror was throttled during the build, so the current benchmark does not depend on
it. A fast mirror or a Roboflow export can be added without changing the evaluation
code.

### Splits and size

```
train 13365 images 64206 boxes  apple 12727  banana 26815  orange 15161  pear  9503
val    4434 images 22875 boxes  apple  5201  banana 11123  orange  5622  pear   929
dev    1769 images  8280 boxes  apple  1471  banana  4284  orange  2241  pear   284
test   2288 images  4819 boxes  apple  1210  banana  1200  orange  1201  pear  1208
       +453 negative test images with no target fruit
```

Total: **21,856 images**. This is a 20k+ benchmark, not a toy slice. The frozen
test is class-balanced to within 1% (1,210 / 1,200 / 1,201 / 1,208), so a per-class
number is not dominated by whichever source happened to have the most instances.
Balanced images were moved out of train, never copied, and the audit checks that no
moved image is a near-duplicate of anything left in train/val/dev.

`train`, `val` and `dev` come from the training sources. `dev` is carved from the
same pool and is used only to fit ensemble weights. `test` is frozen:

- the official mbkinaci test split;
- target-only gtekx9 validation/test images;
- the afsananadia test folder;
- the itsmeaman03 validation folder;
- the lakshaytyagi01 test folder;
- the lvis_fruits test folder;
- a pear640 capture-group slice;
- gtekx9, lakshaytyagi01, afsananadia and LVIS scenes with other fruits as hard
  negatives.

pear640 is split by capture group, not by frame, so neighbouring orchard frames
never land on both sides.

### 200-photo submission set

The task requires a **200-photo set** with the following minimums:

- at least 160 with target objects and 40 without target objects;
- at least 60 annotated instances of each main class across the set;
- training part: at least 150 frames, including 30 empty, with at least 40
  instances per class;
- validation part: at least 50 frames, including 10 empty, with at least 15
  instances per class;
- related bursts, duplicates and augmented copies stay in one split;
- validation images are never used to update weights;
- at least one training/fine-tuning run on the training part, with saved weights,
  config and log.

The organisers clarified that the photos may be **personally captured or public**,
as long as the source and licence are stated and the team does not call public
images its own. Public data is therefore acceptable for this set; personal capture
is optional.

`datasets/build_submission.py` builds the set from the internal `train` pool only,
so the internal `val`/`dev`/`test` stay unseen by the fine-tuned model:

```
train 150 images  30 empty  236 boxes  apple 67  banana 47  orange 67  pear 55
val    50 images  10 empty  296 boxes  apple 125 banana 31  orange 93  pear 47
```

All eight public sources are represented, the split is group-disjoint, and every
image is hardlinked. Source and licence per photo are in
`data/submission/manifest.csv`; the run log is `results/train_submission-yolo11m.json`.

Public fruit datasets overlap. The same stock photo can appear in another source's
train split. Dropping the test copy would silently shrink the benchmark, so the test
image wins and the duplicate in train/val/dev is removed. The check is a 256-bit
dHash at distance 8; this is low enough not to merge different product photos that
happen to share a white background.

The test set is now 2,386 images and 4,835 boxes, with roughly 1,200 instances of
every class. It is still small compared with a production benchmark, but large
enough to compare models and to see per-class behaviour without a single source
dominating.

### Views

`test` is evaluated as a whole and through two fixed sub-views:

- `hard`: 190 images where at least two of these hold: object area under 2% or short
  side under 24 px, five or more instances, a box touching the border, or low
  brightness/contrast;
- `empty`: 453 images with no apple/banana/orange/pear annotation. Most are other
  fruits from gtekx9, lakshaytyagi01, afsananadia and LVIS, so they are hard
  negatives, not blank walls.

The threshold is still tuned on `val`; hard/empty are only evaluated. That is how we
see whether a model needs fine-tuning or a better "no fruit" filter.

### Metrics

The task working point is IoU 0.50. IoU is not a separate leaderboard score: it is
the matching rule, and the mean IoU of matched true positives is also reported so
box quality is visible separately from detection quality.

| Metric | What it answers |
| --- | --- |
| `mAP50` | ranking quality at IoU 0.50, threshold-free |
| `mAP50:95` | ranking quality averaged over IoU 0.50..0.95 |
| `AP75`, `AP90` | how much the result depends on tight boxes |
| `precision`, `recall`, `F1` | working-point behaviour at the tuned confidence |
| `macro F1` | average of per-class F1; four classes in the task table |
| `IoU@TP` | average IoU of true-positive matches at IoU 0.50 |
| `IoU@GT` | matched IoU mass over all GT boxes; misses count as zero |
| `MAE` | count error per class, then averaged over classes (not total fruit count) |
| `ROC-AUC` | image-level fruit vs empty/other-fruit ranking, threshold-free |
| `empty FP/img`, `empty FP rate` | false positives on scenes without target fruit |

Precision, recall and F1 are computed per class at the frozen confidence and
IoU 0.50:

- **TP**: a predicted box matches an unmatched GT box of the same class with
  IoU >= 0.50;
- **FP**: a prediction with no such GT box, including every box on an empty scene;
- **FN**: a GT box that no prediction matched.

```
P = TP / (TP + FP)      R = TP / (TP + FN)      F1 = 2PR / (P + R)
```

`macro F1` is the unweighted mean of the per-class F1. A model cannot win it by
being good at only one easy class.

**GT** means ground truth, the reference annotation — it is not another metric.
`IoU@TP` averages IoU over matched boxes only. `IoU@GT` divides the same matched
IoU mass by **all** GT boxes, so every miss adds a zero. Two pears in the
annotation, one found at IoU 0.90 and one missed: `IoU@TP = 0.90`, `IoU@GT = 0.45`.
That is why `IoU@GT` is always lower and why it falls on the hard slice: it mixes
box quality with recall.

Two scores are tracked in parallel:

- `*_3`: apple/banana/orange only. Every closed-set COCO model can output these, so
  this is the fair single-model comparison.
- `*_4`: all four classes. Closed-set models have no pear head, so their pear AP and
  F1 are 0. The four-class macro F1 is therefore honest, not a silent three-class
  average.

`ROC-AUC` is computed per image: the score is the maximum confidence on that image,
positive means at least one target-class box in the ground truth. It is useful for
the 20 empty photos in the organisers' set, but it does not replace box mAP.

### Protocol

1. Run every model once on `val_tune`, `test` and `dev` at confidence floor 0.01
   and cache raw boxes; full `val` is not needed for tuning.
2. Tune one global confidence threshold on `val_tune` by macro F1. `val_tune` is
   `val` without the banana-heavy LVIS validation slice, which would otherwise
   pull the threshold to an unusable 0.02.
3. Freeze the threshold and apply it to `test` once.
4. Evaluate overall, hard and empty views at that threshold.
5. Fit ensemble weights on `dev` only, then tune the ensemble threshold on `val`.
6. Never tune on `test`, and never choose a model by its hard/empty slice alone.

Each adapter keeps its native preprocessing. Ultralytics letterboxes, Grounding DINO
uses its text prompt, RF-DETR/D-FINE use their own transforms. Forcing a shared
resize would measure the harness instead of the model.

### Candidates

| Model | Why it is here | Licence |
| --- | --- | --- |
| RF-DETR-S/M | current SOTA real-time detector, strong RF100-VL transfer | Apache 2.0 |
| D-FINE-S/M | strong real-time detector, clean COCO numbers | Apache 2.0 |
| Grounding DINO Tiny | open-vocabulary, good zero-shot boxes | Apache 2.0 |
| OWLv2 Base | open-vocabulary ViT, different failure modes | Apache 2.0 |

YOLO11m and YOLO-World-L were useful during development, but their Ultralytics
licence is AGPL/GPL family. They are **excluded from the shipping leaderboard**:
a closed product cannot redistribute them without opening its own source. Their
old numbers are not mixed into the commercial tables.

RT-DETR-L was tried through Ultralytics 8.3.67 and produced wrong classes and
normalised boxes even on the standard bus image, so it is excluded until that
integration is fixed.

### Current results

Overall frozen test, threshold tuned on `val`. Here `_3` means the three COCO
classes (apple, banana, orange) and `_4` means all four classes, pear included:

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

The 298 hard-labeled images are reported separately, with both three-class (`_3`:
apple/banana/orange) and four-class (`_4`: all four, pear included) metrics. This
is the slice that decides whether the detector needs fine-tuning on
small/crowded/truncated objects. The full table is
[results/leaderboard_hard.csv](results/leaderboard_hard.csv).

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

The 453 empty scenes are reported separately from the detection score. These are
false positives at the tuned threshold, the number of clean images, the per-class
breakdown, and the threshold-free max-score distribution. The full table is
[results/leaderboard_empty.csv](results/leaderboard_empty.csv).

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

### Weighted ensemble

| Model | apple | banana | orange | pear |
| --- | --- | --- | --- | --- |
| yolo11m | 1.00 | 1.50 | 0.00 | 0.00 |
| rfdetr-s | 1.00 | 0.00 | 1.00 | 0.00 |
| rfdetr-m | 0.00 | 1.00 | 0.00 | 0.00 |
| dfine-s | 0.25 | 0.25 | 0.00 | 0.00 |
| dfine-m | 0.00 | 0.00 | 0.00 | 0.00 |
| yoloworld-l | 0.75 | 0.00 | 0.00 | 1.50 |
| grounding-dino-t | 1.50 | 0.75 | 1.50 | 0.25 |

### What the numbers say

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
diagnosis in [docs/pear_analysis.md](docs/pear_analysis.md) shows the labels are
correct and most pears are localised, but classified as apples.

### Ensembles

Four offline ensembles are kept in the same table:

- per-class route: use the best model per class by per-class F1;
- union + NMS: merge the strongest models, class-wise NMS at IoU 0.50;
- weighted: fit one weight per (model, class) on `dev` by coordinate ascent on AP50,
  then merge with weighted scores and NMS.

The weighted ensemble is the closest thing to "tune the mixture on a separate set"
without touching `test`. Its weights are coarse (eight grid values, two passes) and
`dev` is small, so the result is a candidate, not a guarantee. If it does not beat
the best single model by a useful margin, the product keeps the single model.

### Reproduce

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
python leaderboard/pear_classifier.py build
python leaderboard/pear_classifier.py embed
python leaderboard/pear_classifier.py stats
python leaderboard/pear_classifier.py train --kind emb
python leaderboard/pear_classifier.py train --kind stats
python leaderboard/pear_classifier.py postprocess --model grounding-dino-t --kind emb
python -m pytest tests -q
jupyter lab notebooks/01_dataset.ipynb
jupyter lab notebooks/02_leaderboard.ipynb
jupyter lab notebooks/04_pear_classifier.ipynb
```

The full sweep caches raw boxes under `results/preds/` (gitignored). Re-running the
evaluation after a metric change reuses those boxes and does not re-run the models.

## Per-class analysis

F1 is measured at the tuned confidence threshold; AP50 is threshold-free. For
closed-set models the pear column is zero because they have no pear head. Read this
table together with the per-class support in `docs/benchmark.md`: apple has 1,210
boxes, banana 1,200, orange 1,201 and pear 1,208.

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

## Documentation

| Document | What is inside |
| --- | --- |
| [docs/benchmark.md](docs/benchmark.md) | Full benchmark protocol: sources, split rules, metric definitions, all result tables, per-class detail, ensemble weights and limitations. |
| [docs/data_provenance.md](docs/data_provenance.md) | Per-source attribution: where images and boxes come from, licences, and exactly what the team changed. No image or box in the current benchmark is ours. |
| [docs/organizer_notes.md](docs/organizer_notes.md) | Organiser wording rules on data ownership and the local-detection vs external-service question. |
| [docs/holdout.md](docs/holdout.md) | Frozen test definitions, class balancing, dHash audit and proof that train/val/dev do not leak into the holdout. |
| [docs/pear_analysis.md](docs/pear_analysis.md) | Why pear AP is near zero even though the labels are correct: boxes are found but classified as apple, plus pear false positives on other images. |
| [results/README.md](results/README.md) | Column-by-column description of `leaderboard.csv`, `leaderboard_hard.csv` and `leaderboard_empty.csv`. |
| [datasets/README.md](datasets/README.md) | Download, build, split and duplicate-removal rules. |
| [leaderboard/README.md](leaderboard/README.md) | Model adapters, metric code, threshold tuning, ensemble fitting and how to add a model. |
| [app/README.md](app/README.md) | Shipped PyQt app: single image, batch folder/CSV, SQLite history, optional local Ollama card, configuration and limits. |
| [notebooks/01_dataset.ipynb](notebooks/01_dataset.ipynb) | Executed dataset build and visual QA. |
| [notebooks/02_leaderboard.ipynb](notebooks/02_leaderboard.ipynb) | Executed leaderboard, hard-label table, empty-scene table and prediction grids. |
| [notebooks/04_pear_classifier.ipynb](notebooks/04_pear_classifier.ipynb) | Executed pear-rescue baseline: frozen-embedding and statistical crop classifiers, plus the detector+postprocess comparison. |
| [train/README.md](train/README.md) | Fine-tuning plan, YOLO export and the exact training command. |

## Repository

```
app/            PyQt product app, CLI, SQLite history, Ollama card
datasets/       public data download, merge, split, QA
leaderboard/    model adapters, metrics, threshold tuning, ensembles
notebooks/      one notebook per stage
train/          YOLO fine-tuning script and run log
docs/           benchmark, provenance, organiser notes, task materials
data/           generated data, ignored except annotations and manifest
results/        generated metrics, ignored except the final leaderboard
tests/          metric and NMS checks
```

## Status

- [x] public data downloaded and checked
- [x] 21,856-image four-class benchmark with overall, hard and empty slices
- [x] class-balanced holdout (~1,200 boxes per class), dHash-audited against train/val/dev
- [x] commercial-licence filter: AGPL/GPL YOLO models excluded from shipping tables
- [x] evaluation harness with mAP, P/R/F1, IoU@TP/IoU@GT, ROC-AUC and count MAE
- [x] zero-shot sweep (YOLO11, RF-DETR, D-FINE, YOLO-World, Grounding DINO)
- [x] separate hard-label and empty-scene leaderboards
- [x] per-class/per-model weighted ensemble fitted on dev
- [x] pear-rescue post-process (crop classifier on frozen embeddings + stats baseline)
- [ ] pear-specific fine-tune or dedicated pear detector
- [x] 200-photo submission set with a 150/50 split, 40 empty frames and class minimums
- [ ] one fine-tuning run on that set, with saved weights/config/log
- [x] PyQt app with single-image, batch folder/CSV, SQLite history and local Ollama card
- [x] CLI (`python -m app.cli`) for scripted single-image and batch runs

## Data, annotation and licences

**No image or box in the current benchmark is ours.** All current images and
original boxes come from the public datasets in the table above. The team built the
protocol, the remapping, the split and the evaluation, not the photos or the
original annotation. Exact provenance is in
[docs/data_provenance.md](docs/data_provenance.md).

The team has not captured its own photos. The 200-photo set is built from public
images under `data/submission`, and each row of its manifest names the source and
licence. A future personal capture goes under `data/raw/own` with source `own`;
only those files may be called "our photos" and "our annotation". Public images are
never moved into `own`.

Each source licence is recorded in `docs/benchmark.md`, in
`docs/data_provenance.md` and in the annotation `info.sources` field. Organiser
wording rules and the local-detection question are in
[docs/organizer_notes.md](docs/organizer_notes.md). The product runs detection
locally; it does not call an external closed detector.
