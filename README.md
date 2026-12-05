# Fruit detector

Hackathon product for finding apples, bananas, oranges and pears in photos. The user
opens one image or a folder/CSV of images, sees boxes and per-class counts right
away, saves a scene to a local database, and can reopen or export the history later.

The strongest model, and the shipping target, is **rfdetr-m-ft**, a four-class
fine-tune of RF-DETR-M (Apache 2.0): **0.675 mAP50_4 / 0.645 macro F1_4**, pear
AP50 0.941 and 0.27 empty-scene false positives per image on the frozen holdout.
The PyQt6 desktop app adds single-image and batch modes, SQLite history and an
optional KBJU card from a local `qwen3.5:4b` through Ollama. No image or box is
sent to an external detector API.

The app's zero-setup default is RF-DETR-S + `pearfix`, which needs no training
run. To use the fine-tune, keep the checkpoint under
`runs/rfdetr/fruit-rfdetr-m-v2` and start with:

```bash
FRUIT_MODEL=rfdetr-m-ft python -m app
# Windows PowerShell: $env:FRUIT_MODEL="rfdetr-m-ft"; python -m app
```

## Quick start

```bash
pip install -r requirements.txt
python -m app                 # desktop app
python -m app.cli image photo.jpg
python -m app.cli folder ./photos --out ./out
```

The first detection loads the detector weights; with the default model it also
loads the pear classifier. Model assets and the full app guide are in
[app/README.md](app/README.md).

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

So the repository contains a frozen internal benchmark. It is a development tool,
not a product feature. Its job is to make model choices reproducible and to expose
the pear/hard/empty gaps before a model is committed to the app.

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

`lakshaytyagi01` and `lvis_fruits` are the main expansion: about 8.3k and 7.5k
usable images, target-only images with boxes, other-fruit images as negatives, and
mixed target/other images dropped. Pear boxes come almost entirely from pear640 (7,310
train) and gtekx9 (1,895 train); LVIS adds only 298 train and 5 test pear boxes.

COCO val2017 is an optional extra slice in `datasets/build.py`. The official S3
mirror was throttled during the build, so the current benchmark does not include
COCO and does not depend on it. A fast mirror or a Roboflow export can be added
without changing the evaluation code.

### Splits and size

```
train 13365 images 64206 boxes  apple 12727  banana 26815  orange 15161  pear  9503
val    4434 images 22875 boxes  apple  5201  banana 11123  orange  5622  pear   929
dev    1769 images  8280 boxes  apple  1471  banana  4284  orange  2241  pear   284
test   2288 images  4819 boxes  apple  1210  banana  1200  orange  1201  pear  1208
       (453 of these test images have no target fruit)
```

Total: **21,856 images**. This is a 20k+ benchmark, not a toy slice. The frozen
test is class-balanced to within 1% (1,210 / 1,200 / 1,201 / 1,208), so a per-class
number is not dominated by whichever source happened to have the most instances.
Balanced images were moved out of train, never copied, and the audit checks that no
moved image is a near-duplicate of anything left in train/val/dev.

`train`, `val` and `dev` come from the training sources. `dev` is carved from the
same pool and is reserved for ensemble weight fitting; the shipping model does not
use it. `test` is frozen:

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
`data/submission/manifest.csv`. A full 8-epoch RF-DETR-M run on this set is kept
as `results/train_submission-rfdetr-m.json` plus its log; its 50-image validation
peaks at 0.146 mAP50, which is expected with 150 training frames. It demonstrates
the required pipeline; the shipping model uses the larger expanded pool instead
(see [docs/finetune.md](docs/finetune.md)).

Public fruit datasets overlap. The same stock photo can appear in another source's
train split. Dropping the test copy would silently shrink the benchmark, so the test
image wins and the duplicate in train/val/dev is removed. The check is a 256-bit
dHash at distance 8; this is low enough not to merge different product photos that
happen to share a white background.

### Views

`test` is evaluated as a whole and through three fixed sub-views:

- `hard`: 298 images where at least two of these hold: object area under 2% or
  short side under 24 px, five or more instances, a box touching the border, or
  low brightness/contrast;
- `empty`: 453 images with no apple/banana/orange/pear annotation. Most are other
  fruits from gtekx9, lakshaytyagi01, afsananadia and LVIS, so they are hard
  negatives, not blank walls;
- `occluded`: 121 images where a target box overlaps another box or a
  branch/leaf, used only as a report.

The threshold is tuned on `val_tune`; all three views are only evaluated. That is
how we see whether a model needs fine-tuning or a better "no fruit" filter.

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
4. Evaluate overall plus the hard, empty and occluded views at that threshold.
5. Select ensemble members per class on `val_tune`; `dev` is reserved for weight
   fitting and is not used by the shipping model.
6. Never tune on `test`, and never choose a model by its hard/empty slice alone.

Each adapter keeps its native preprocessing. Ultralytics letterboxes, Grounding DINO
uses its text prompt, RF-DETR/D-FINE use their own transforms. Forcing a shared
resize would measure the harness instead of the model.

### Candidates

| Model | Why it is here | Licence | Status |
| --- | --- | --- | --- |
| RF-DETR-S/M | strong real-time detector, RF100-VL transfer | Apache 2.0 | evaluated; M also fine-tuned |
| D-FINE-S/M | strong real-time detector, clean COCO numbers | Apache 2.0 | evaluated |
| Grounding DINO Tiny | open-vocabulary, good zero-shot boxes | Apache 2.0 | evaluated |
| OWLv2 Base | open-vocabulary ViT, different failure modes | Apache 2.0 | adapter ready, not run overnight |

YOLO11m and YOLO-World-L were useful during development, but their Ultralytics
licence is AGPL/GPL family. They are **excluded from the shipping leaderboard**:
a closed product cannot redistribute them without opening its own source. Their
old numbers are not mixed into the commercial tables.

RT-DETR-L was tried through Ultralytics 8.3.67 and produced wrong classes and
normalised boxes even on the standard bus image, so it is excluded until that
integration is fixed.

### Current results

Overall frozen test, threshold tuned on `val_tune`. Here `_3` means the three
COCO classes (apple, banana, orange) and `_4` means all four classes, pear
included. `rfdetr-m-ft` is the four-class fine-tune described in
[docs/finetune.md](docs/finetune.md); it is the shipping target, while the app's
zero-setup default remains RF-DETR-S + pearfix.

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

Two-stage pear rescue applied to each base detector. It remains useful for the
zero-shot detectors; the `rfdetr-m-ft` row is shown for completeness and is worse
than the fine-tune alone:

| Model | pear thr | mAP50_3 | mAP50_4 | Macro F1_4 | Pear AP50 | Pear F1 | Empty FP/img |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft+pearfix-emb | 0.500 | 0.559 | 0.647 | 0.635 | 0.908 | 0.877 | 0.274 |
| rfdetr-s+pearfix-emb | 0.700 | 0.550 | 0.501 | 0.541 | 0.354 | 0.529 | 0.717 |
| rfdetr-m+pearfix-emb | 0.650 | 0.555 | 0.498 | 0.539 | 0.329 | 0.511 | 0.678 |
| dfine-s+pearfix-emb | 0.850 | 0.522 | 0.474 | 0.523 | 0.330 | 0.509 | 1.113 |
| dfine-m+pearfix-emb | 0.700 | 0.530 | 0.473 | 0.521 | 0.300 | 0.483 | 0.709 |
| grounding-dino-t+pearfix-emb | 0.700 | 0.512 | 0.465 | 0.514 | 0.323 | 0.505 | 1.483 |

### Hard-label slice

The 298 hard-labeled images are reported separately, with both three-class (`_3`:
apple/banana/orange) and four-class (`_4`: all four, pear included) metrics. This
is the slice that decides whether the detector needs fine-tuning on
small/crowded/truncated objects. The full table is
[results/leaderboard_hard.csv](results/leaderboard_hard.csv).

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
| ens_best_plus_pear | 0.512 | 0.351 | 0.140 | 0.448 | 0.207 | 0.886 | 0.397 | 0.724 | 1.477 | 0.384 | 0.155 |
| rfdetr-s | 0.507 | 0.343 | 0.138 | 0.458 | 0.205 | 0.881 | 0.404 | 0.708 | 1.512 | 0.380 | 0.154 |
| grounding-dino-t+pearfix-emb | 0.491 | 0.366 | 0.147 | 0.456 | 0.216 | 0.896 | 0.408 | 0.793 | 1.224 | 0.447 | 0.261 |
| dfine-m | 0.482 | 0.329 | 0.135 | 0.376 | 0.190 | 0.880 | 0.331 | 0.741 | 1.509 | 0.361 | 0.142 |
| dfine-s | 0.477 | 0.335 | 0.132 | 0.423 | 0.195 | 0.887 | 0.376 | 0.730 | 1.500 | 0.358 | 0.146 |
| grounding-dino-t | 0.477 | 0.356 | 0.130 | 0.460 | 0.199 | 0.896 | 0.412 | 0.674 | 1.545 | 0.358 | 0.150 |

### Empty-scene slice

The 453 empty scenes are reported separately from the detection score. The table
lists false positives at the tuned threshold, the number of clean images, the
per-class breakdown and the threshold-free max-score distribution. The full table
is [results/leaderboard_empty.csv](results/leaderboard_empty.csv).

| Model | Images | FP total | FP/img | FP rate | Images with FP | apple | banana | orange | pear | mean max score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 453 | 124 | 0.274 | 0.071 | 32 | 37 | 27 | 30 | 30 | 0.077 |
| rfdetr-m-ft+pearfix-emb | 453 | 124 | 0.274 | 0.071 | 32 | 58 | 27 | 30 | 9 | 0.077 |
| ens_union | 453 | 251 | 0.554 | 0.166 | 75 | 83 | 24 | 144 | 0 | 0.276 |
| rfdetr-m | 453 | 307 | 0.678 | 0.194 | 88 | 104 | 24 | 179 | 0 | 0.246 |
| rfdetr-m+pearfix-emb | 453 | 307 | 0.678 | 0.194 | 88 | 97 | 24 | 179 | 7 | 0.246 |
| ens_best_plus_pear | 453 | 318 | 0.702 | 0.199 | 90 | 104 | 24 | 179 | 11 | 0.262 |
| dfine-m | 453 | 321 | 0.709 | 0.269 | 122 | 121 | 33 | 167 | 0 | 0.404 |
| rfdetr-s | 453 | 325 | 0.717 | 0.199 | 90 | 113 | 19 | 193 | 0 | 0.248 |
| ens_route | 453 | 357 | 0.788 | 0.236 | 107 | 22 | 56 | 279 | 0 | 0.334 |
| dfine-s | 453 | 504 | 1.113 | 0.342 | 155 | 206 | 59 | 239 | 0 | 0.452 |
| grounding-dino-t | 453 | 672 | 1.483 | 0.329 | 149 | 223 | 44 | 387 | 18 | 0.257 |

### Occluded view

The 121-image occluded sub-view (partially hidden fruit, other boxes in front) is
report-only: nothing is tuned on it. `rfdetr-m-ft` keeps the best four-class AP
and the best pear AP under occlusion.

| Model | conf | mAP50_3 | mAP50_4 | Macro F1_4 | Pear AP50 |
| --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 0.410 | 0.504 | 0.524 | 0.087 | 0.584 |
| rfdetr-m+pearfix-emb | 0.440 | 0.542 | 0.491 | 0.067 | 0.337 |
| dfine-s+pearfix-emb | 0.620 | 0.499 | 0.478 | 0.062 | 0.416 |
| rfdetr-s+pearfix-emb | 0.430 | 0.520 | 0.474 | 0.069 | 0.337 |
| rfdetr-m | 0.440 | 0.538 | 0.403 | 0.061 | 0.000 |

### What the numbers say

The four-class fine-tune is the clear winner: **0.675 mAP50_4**, **0.645 macro
F1_4**, **0.941 pear AP50** and **0.274 empty FP/img**. It beats the best
two-stage pipeline (RF-DETR-S + pearfix: 0.501 / 0.541) by a wide margin and is
also the best model on the hard slice (0.657 mAP50_4, F1 0.353) and under
occlusion (0.524 mAP50_4, pear AP 0.584). Pear was the blocker for every
zero-shot model; the fine-tune moves its AP50 from 0 (closed-set) or 0.35
(two-stage pearfix) to 0.94.

`ens_route` has the highest three-class mAP50 (0.603) because it can pick a
different detector per class, but its four-class score collapses (0.452) as soon
as pear is included at the shared threshold. It is a useful upper bound on
routing, not a product model.

The remaining weak class is **orange** (F1 0.416, AP50 0.424). Orange is the
smallest-object class in the holdout (46% of boxes under 2% of the image), and
it is the main source of empty-scene false positives. Banana, apple and pear are
all above 0.60 AP50. Per-class confidence thresholds would add a further +0.012
macro F1_4 (0.645 → 0.657) but break the single-threshold protocol used across
the leaderboard, so they are kept as a product option, not a reported number.

Hard F1 is low because one global threshold is tuned on the overall `val_tune`
distribution; hard mAP is the threshold-free number to compare.

### Ensembles

Three offline ensembles are kept in the same table:

- per-class route: use the best member per class by per-class F1 on `val_tune`;
- union + NMS: merge the strongest base models, class-wise NMS at IoU 0.50;
- best base model + the best pear source (`ens_best_plus_pear`).

Post-process rows (`+pearfix-emb`, `+boxverifier`) are valid members: they carry
remapped category ids and a full four-class score. Before that change the
ensembles looked at base detectors only and their pear AP was 0.

The route ensemble wins the three-class metric because it can pick a different
detector per class, but with one shared confidence threshold it loses pear
entirely. A weighted ensemble was prototyped in `ensemble_tune.py` but is not in
the shipping table: the coordinate-ascent search was too slow to finish reliably
overnight, and the fine-tune already dominates every four-class view.

### Reproduce

```bash
pip install -r requirements.txt
python datasets/download.py
python datasets/build.py --dedup-dist 8
python datasets/fill_holdout.py --quota 1200
python datasets/holdout_audit.py
python datasets/build_submission.py
python leaderboard/run.py --models rfdetr-s,rfdetr-m,dfine-s,dfine-m,grounding-dino-t
python leaderboard/pear_classifier.py build
python leaderboard/pear_classifier.py embed
python leaderboard/pear_classifier.py stats
python leaderboard/pear_classifier.py train --kind emb
python leaderboard/pear_classifier.py train --kind stats
python leaderboard/pear_classifier.py postprocess --model grounding-dino-t --kind emb
# four-class detector fine-tune (needs a GPU; see docs/finetune.md)
pip install -r requirements-train.txt
python datasets/hard_mining.py
python datasets/synthesize_hard.py --per-image 1
python datasets/build_finetune.py
python datasets/build_finetune_subset.py
python train/finetune_rfdetr.py --data data/finetune_sub/data.yaml \
    --epochs 4 --batch-size 2 --grad-accum 2 --img-size 512 \
    --name fruit-rfdetr-m-v2
python leaderboard/run.py --models rfdetr-m-ft
# derived tables, slices, occluded view, tests
powershell -ExecutionPolicy Bypass -File train/rebuild_results.ps1
jupyter lab notebooks/01_dataset.ipynb
jupyter lab notebooks/02_leaderboard.ipynb
jupyter lab notebooks/03_finetune.ipynb
jupyter lab notebooks/04_pear_classifier.ipynb
```

The full sweep caches raw boxes under `results/preds/` (gitignored). Re-running the
evaluation after a metric change reuses those boxes and does not re-run the models.

## Per-class analysis

F1 is measured at the tuned confidence threshold; AP50 is threshold-free. For
zero-shot closed-set models the pear column is zero because they have no pear
head; `rfdetr-m-ft` learns it. Read this table together with the per-class support
in `docs/benchmark.md`: apple has 1,210 boxes, banana 1,200, orange 1,201 and pear
1,208.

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

## Documentation

| Document | What is inside |
| --- | --- |
| [docs/benchmark.md](docs/benchmark.md) | Full benchmark protocol: sources, split rules, metric definitions, all result tables, per-class F1/AP50, ensembles and limitations. |
| [docs/data_provenance.md](docs/data_provenance.md) | Per-source attribution: where images and boxes come from, licences, and exactly what the team changed. No image or box in the current benchmark is ours. |
| [docs/organizer_notes.md](docs/organizer_notes.md) | Organiser wording rules on data ownership and the local-detection vs external-service question. |
| [docs/holdout.md](docs/holdout.md) | Frozen test definitions, class balancing, dHash audit and proof that train/val/dev do not leak into the holdout. |
| [docs/hard_examples.md](docs/hard_examples.md) | Occluded test view, hard-image mining, synthetic occlusions and the expanded fine-tune pool. |
| [docs/finetune.md](docs/finetune.md) | Four-class RF-DETR-M fine-tune: data subset, training command and evaluation. |
| [docs/thresholds.md](docs/thresholds.md) | Per-class PR curves: no gain on zero-shot models, +0.012 macro F1 on the fine-tune. |
| [docs/pear_analysis.md](docs/pear_analysis.md) | Why pear AP is near zero even though the labels are correct: boxes are found but classified as apple, plus pear false positives on other images. |
| [results/README.md](results/README.md) | Column-by-column description of the overall, hard, empty and occluded leaderboards. |
| [datasets/README.md](datasets/README.md) | Download, build, split, duplicate-removal and hard-example rules. |
| [leaderboard/README.md](leaderboard/README.md) | Model adapters, metric code, threshold tuning, ensembles, the box verifier and how to add a model. |
| [app/README.md](app/README.md) | PyQt app: single image, batch folder/CSV, SQLite history, optional local Ollama card, configuration and limits. |
| [notebooks/01_dataset.ipynb](notebooks/01_dataset.ipynb) | Executed dataset build and visual QA. |
| [notebooks/02_leaderboard.ipynb](notebooks/02_leaderboard.ipynb) | Executed leaderboard, hard-label table, empty-scene table and prediction grids. |
| [notebooks/03_finetune.ipynb](notebooks/03_finetune.ipynb) | Fine-tune data inspection, training curves and holdout comparison. |
| [notebooks/04_pear_classifier.ipynb](notebooks/04_pear_classifier.ipynb) | Executed pear-rescue baseline: frozen-embedding and statistical crop classifiers, plus the detector+postprocess comparison. |
| [train/README.md](train/README.md) | RF-DETR fine-tuning, hard-pool building and the exact training command. |

## Repository

```
app/            PyQt app, CLI, SQLite history, Ollama card
datasets/       download, merge, split, hard mining, fine-tune builders
leaderboard/    adapters, metrics, threshold tuning, ensembles, verifier
notebooks/      one executed notebook per stage
train/          RF-DETR fine-tuning and result-rebuild scripts
docs/           benchmark, fine-tune, provenance, organiser notes
data/           generated data, ignored except annotations and manifests
results/        committed leaderboards/JSON; raw predictions ignored
tests/          metric, split and app checks
```

## Status

- [x] public data downloaded and checked
- [x] 21,856-image four-class benchmark with overall, hard, empty and occluded views
- [x] class-balanced holdout (~1,200 boxes per class), dHash-audited against train/val/dev
- [x] commercial-licence filter: AGPL/GPL YOLO models excluded from shipping tables
- [x] evaluation harness with mAP, P/R/F1, IoU@TP/IoU@GT, ROC-AUC and count MAE
- [x] zero-shot sweep (YOLO11, RF-DETR, D-FINE, YOLO-World, Grounding DINO)
- [x] separate hard, empty and occluded leaderboards
- [x] per-class routing and union+NMS ensembles over commercial members
- [x] pear-rescue post-process (crop classifier on frozen embeddings + stats baseline)
- [x] five-class box verifier (apple/banana/orange/pear/other) on crop embeddings
- [x] hard/occluded slice + hard-image mining + synthetic occlusions for fine-tuning
- [x] expanded fine-tune pool (extra public sources, hard duplicates, banana cap)
- [x] four-class RF-DETR-M fine-tune: 0.675 mAP50_4 / 0.645 macro F1_4, pear AP 0.941
- [x] 200-photo submission set with a 150/50 split, 40 empty frames and class minimums
- [x] one fine-tuning run on the 200-photo submission set (8 epochs, saved weights/config/log)
- [x] PyQt app with single-image, batch folder/CSV, SQLite history and local Ollama card
- [x] CLI (`python -m app.cli`) for scripted single-image and batch runs

## Data, annotation and licences

**No image or box in the current benchmark is ours.** All current images and
original boxes come from the public datasets in the table above. The team built the
protocol, the remapping, the split and the evaluation, not the photos or the
original annotation. Exact provenance is in
[docs/data_provenance.md](docs/data_provenance.md). The extra sources used only for
fine-tuning (abrars2, andrewmvd, pfruitlet640, james831) never enter the benchmark
and are listed with their licences in
[docs/hard_examples.md](docs/hard_examples.md).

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
