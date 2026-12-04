# Fruit detector

Hackathon app for finding apples, bananas, oranges and pears in photos. The user
opens one image or a folder/CSV of images, sees boxes and per-class counts right
away, saves a scene to a local database, and can reopen or export the history later.

The final interface is a PyQt desktop app. A zero-shot model is enough to start,
but the plan is to ship a fine-tuned detector trained on the team's own photos.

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
| [COCO val2017](https://cocodataset.org/#detection-2017) | apple, banana, orange | CC BY 4.0 annotations | optional extra slice |

`itsmeaman03` has nine fruit classes. Only images whose labels are a subset of
apple/banana/orange are used. Other fruits are dropped rather than silently turned
into false negatives. `afsananadia` labels apple/banana/orange and treats grapes,
guava, mango, papaya and the rest as negative scenes.

COCO val2017 is planned as an extra statistically stable slice. The official S3
mirror was throttled during the build, so the current benchmark does not depend on
it. A fast mirror or a Roboflow export can be added without changing the evaluation
code.

### Splits and size

```
train 1757 images 11303 boxes  apple 1605  banana 206  orange 193  pear 9299
val    214 images  1144 boxes  apple  200  banana  31  orange  28  pear  885
dev    153 images   512 boxes  apple  223  banana  36  orange  28  pear  225
test   685 images  1996 boxes  apple  785  banana  89  orange  78  pear 1044
       +176 negative test images with no target fruit
```

`train`, `val` and `dev` come from the training sources. `dev` is carved from the
same pool and is used only to fit ensemble weights. `test` is frozen:

- the official mbkinaci test split;
- target-only gtekx9 validation/test images;
- the afsananadia test folder;
- the itsmeaman03 validation folder;
- a pear640 capture-group slice;
- gtekx9 and afsananadia scenes with other fruits as hard negatives.

pear640 is split by capture group, not by frame, so neighbouring orchard frames
never land on both sides.

Public fruit datasets overlap. The same stock photo can appear in another source's
train split. Dropping the test copy would silently shrink the benchmark, so the test
image wins and the duplicate in train/val/dev is removed. The check is a 256-bit
dHash at distance 8; this is low enough not to merge different product photos that
happen to share a white background.

The test set is still only 685 images, with pear dominating the boxes and banana/
orange represented by fewer than 100 instances each. Per-class numbers for those
two classes are noisy. The benchmark is big enough to rank models, not big enough
for narrow confidence claims.

### Views

`test` is evaluated as a whole and through two fixed sub-views:

- `hard`: 121 images where at least two of these hold: object area under 2% or short
  side under 24 px, five or more instances, a box touching the border, or low
  brightness/contrast;
- `empty`: 176 images with no apple/banana/orange/pear annotation. Most are other
  fruits from gtekx9 and afsananadia, so they are hard negatives, not blank walls.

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
| `MAE` | mean absolute error of the object count per image |
| `ROC-AUC` | image-level fruit vs empty/other-fruit ranking, threshold-free |
| `empty FP/img`, `empty FP rate` | false positives on scenes without target fruit |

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

1. Run every model once per split at confidence floor 0.01 and cache raw boxes.
2. Tune one global confidence threshold on `val` by macro F1.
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
| YOLO11m | fast, easy to fine-tune, strong baseline | AGPL-3.0 |
| YOLO-World-L | open-vocabulary, four classes zero-shot | GPL/AGPL family |
| Grounding DINO Tiny | open-vocabulary, good zero-shot boxes | Apache 2.0 |
| OWLv2 Base | open-vocabulary ViT, different failure modes | Apache 2.0 |

RT-DETR-L was tried through Ultralytics 8.3.67 and produced wrong classes and
normalised boxes even on the standard bus image, so it is excluded until that
integration is fixed.

### Current results

Overall frozen test, threshold tuned on `val`. Here `_3` means the three COCO
classes (apple, banana, orange) and `_4` means all four classes, pear included:

| Model | conf | mAP50 | mAP50:95 | P | R | F1 | IoU@TP | IoU@GT | ROC-AUC | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_weighted | 0.940 | 0.541 | 0.355 | 0.542 | 0.486 | 0.503 | 0.830 | 0.407 | 0.914 | 0.873 |
| grounding-dino-t | 0.580 | 0.518 | 0.363 | 0.499 | 0.529 | 0.467 | 0.843 | 0.454 | 0.880 | 1.032 |
| rfdetr-m | 0.560 | 0.479 | 0.301 | 0.457 | 0.622 | 0.468 | 0.824 | 0.521 | 0.869 | 1.400 |
| rfdetr-s | 0.460 | 0.461 | 0.295 | 0.393 | 0.694 | 0.448 | 0.827 | 0.583 | 0.853 | 1.758 |
| yoloworld-l | 0.700 | 0.453 | 0.296 | 0.497 | 0.535 | 0.454 | 0.830 | 0.455 | 0.857 | 1.127 |
| dfine-m | 0.870 | 0.446 | 0.292 | 0.489 | 0.441 | 0.418 | 0.842 | 0.369 | 0.852 | 1.260 |
| ens_union | 0.630 | 0.441 | 0.290 | 0.455 | 0.690 | 0.494 | 0.829 | 0.585 | 0.870 | 1.289 |
| ens_route | 0.460 | 0.429 | 0.292 | 0.530 | 0.593 | 0.539 | 0.832 | 0.500 | 0.825 | 0.901 |
| yolo11m | 0.530 | 0.428 | 0.269 | 0.392 | 0.587 | 0.415 | 0.816 | 0.485 | 0.848 | 1.496 |
| dfine-s | 0.850 | 0.400 | 0.268 | 0.481 | 0.357 | 0.371 | 0.829 | 0.297 | 0.844 | 1.215 |
| ens_best_plus_pear | 0.580 | 0.382 | 0.282 | 0.499 | 0.529 | 0.467 | 0.843 | 0.454 | 0.858 | 1.032 |

| Model | mAP50_4 | mAP50:95_4 | Macro F1_4 | IoU@TP_4 | IoU@GT_4 | ROC-AUC_4 | Hard mAP50 | Empty FP/img | Pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_weighted | 0.408 | 0.267 | 0.378 | 0.623 | 0.305 | 0.834 | 0.527 | 0.324 | 0.009 |
| grounding-dino-t | 0.389 | 0.272 | 0.350 | 0.632 | 0.341 | 0.818 | 0.543 | 0.648 | 0.001 |
| rfdetr-m | 0.359 | 0.226 | 0.351 | 0.618 | 0.391 | 0.864 | 0.446 | 0.710 | 0.000 |
| rfdetr-s | 0.346 | 0.221 | 0.336 | 0.620 | 0.437 | 0.864 | 0.459 | 1.142 | 0.000 |
| yoloworld-l | 0.342 | 0.223 | 0.340 | 0.623 | 0.341 | 0.822 | 0.581 | 0.631 | 0.009 |
| dfine-m | 0.335 | 0.219 | 0.313 | 0.632 | 0.277 | 0.845 | 0.474 | 0.312 | 0.000 |
| ens_union | 0.331 | 0.217 | 0.371 | 0.622 | 0.439 | 0.869 | 0.459 | 0.824 | 0.000 |
| ens_route | 0.322 | 0.219 | 0.404 | 0.624 | 0.375 | 0.699 | 0.422 | 0.449 | 0.000 |
| yolo11m | 0.321 | 0.202 | 0.311 | 0.612 | 0.364 | 0.800 | 0.483 | 1.227 | 0.000 |
| dfine-s | 0.300 | 0.201 | 0.278 | 0.622 | 0.223 | 0.811 | 0.453 | 0.358 | 0.000 |
| ens_best_plus_pear | 0.286 | 0.212 | 0.350 | 0.632 | 0.341 | 0.741 | 0.348 | 0.648 | 0.000 |

### Hard-label slice

The 121 hard-labeled images are reported separately, with both three-class (`_3`:
apple/banana/orange) and four-class (`_4`: all four, pear included) metrics. This
is the slice that decides whether the detector needs fine-tuning on
small/crowded/truncated objects. The full table is
[results/leaderboard_hard.csv](results/leaderboard_hard.csv).

| Model | mAP50_3 | mAP50:95_3 | P_3 | R_3 | F1_3 | IoU@TP_3 | IoU@GT_3 | ROC-AUC_3 | MAE_3 | mAP50_4 | F1_4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yoloworld-l | 0.581 | 0.439 | 0.128 | 0.515 | 0.155 | 0.888 | 0.458 | 0.899 | 2.413 | 0.447 | 0.117 |
| grounding-dino-t | 0.543 | 0.401 | 0.136 | 0.355 | 0.166 | 0.578 | 0.309 | 0.878 | 2.116 | 0.410 | 0.125 |
| ens_weighted | 0.527 | 0.387 | 0.129 | 0.325 | 0.148 | 0.581 | 0.283 | 0.927 | 2.347 | 0.406 | 0.111 |
| yolo11m | 0.483 | 0.352 | 0.096 | 0.633 | 0.127 | 0.871 | 0.549 | 0.858 | 3.256 | 0.362 | 0.095 |
| dfine-m | 0.474 | 0.348 | 0.055 | 0.298 | 0.058 | 0.886 | 0.260 | 0.723 | 3.752 | 0.355 | 0.043 |
| rfdetr-s | 0.459 | 0.341 | 0.093 | 0.700 | 0.139 | 0.867 | 0.607 | 0.802 | 3.992 | 0.344 | 0.104 |
| ens_union | 0.459 | 0.342 | 0.118 | 0.659 | 0.169 | 0.886 | 0.587 | 0.838 | 2.612 | 0.344 | 0.127 |
| dfine-s | 0.453 | 0.332 | 0.079 | 0.219 | 0.074 | 0.585 | 0.188 | 0.805 | 3.595 | 0.340 | 0.055 |
| rfdetr-m | 0.446 | 0.323 | 0.104 | 0.626 | 0.143 | 0.872 | 0.547 | 0.824 | 3.331 | 0.334 | 0.108 |
| ens_route | 0.422 | 0.326 | 0.139 | 0.455 | 0.173 | 0.885 | 0.401 | 0.845 | 2.107 | 0.317 | 0.130 |
| ens_best_plus_pear | 0.348 | 0.259 | 0.136 | 0.355 | 0.166 | 0.578 | 0.309 | 0.842 | 2.116 | 0.261 | 0.125 |

### Empty-scene slice

The 176 empty scenes are reported separately from the detection score. These are
false positives at the tuned threshold, the number of clean images, the per-class
breakdown, and the threshold-free max-score distribution. The full table is
[results/leaderboard_empty.csv](results/leaderboard_empty.csv).

| Model | Images | FP total | FP/img | FP rate | Images with FP | apple | banana | orange | pear | mean max score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dfine-m | 176 | 55 | 0.312 | 0.170 | 30 | 3 | 3 | 49 | 0 | 0.524 |
| ens_weighted | 176 | 57 | 0.324 | 0.125 | 22 | 18 | 6 | 31 | 2 | 0.602 |
| dfine-s | 176 | 63 | 0.358 | 0.182 | 32 | 12 | 6 | 45 | 0 | 0.570 |
| ens_route | 176 | 79 | 0.449 | 0.188 | 33 | 28 | 2 | 49 | 0 | 0.160 |
| yoloworld-l | 176 | 111 | 0.631 | 0.227 | 40 | 21 | 1 | 89 | 0 | 0.373 |
| ens_best_plus_pear | 176 | 114 | 0.648 | 0.165 | 29 | 28 | 2 | 84 | 0 | 0.105 |
| grounding-dino-t | 176 | 114 | 0.648 | 0.165 | 29 | 28 | 2 | 84 | 0 | 0.382 |
| rfdetr-m | 176 | 125 | 0.710 | 0.239 | 42 | 29 | 1 | 95 | 0 | 0.332 |
| ens_union | 176 | 145 | 0.824 | 0.244 | 43 | 40 | 1 | 104 | 0 | 0.240 |
| rfdetr-s | 176 | 201 | 1.142 | 0.307 | 54 | 54 | 2 | 145 | 0 | 0.337 |
| yolo11m | 176 | 216 | 1.227 | 0.409 | 72 | 66 | 10 | 140 | 0 | 0.376 |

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

The weighted ensemble is the best overall compromise: 0.541 mAP50_3, 0.503 macro
F1_3, 0.408 mAP50_4, 0.378 macro F1_4, 0.914 ROC-AUC_3 and 0.324 empty FP/img. It
does not fix pear (AP50 0.009, F1 0) and loses slightly on the hard slice (0.527 vs
0.543 for Grounding DINO). If the product optimises mAP, the weighted ensemble is
the candidate; if it optimises simplicity, Grounding DINO or RF-DETR-M is enough.

Hard F1 is low for every model because the global threshold is tuned on the full
`val` split; hard mAP is the threshold-free number to compare. The empty table shows
orange is the main false-positive class for closed models, while open-vocabulary
models spread errors across apple and orange. Pear remains the blocker: no
zero-shot model gets usable pear AP/F1, so the next step is a pear-specific
fine-tune or dedicated detector, not a full four-class retrain by default.

### Ensembles

Three offline ensembles are kept in the same table:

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
python leaderboard/run.py
python leaderboard/ensembles.py
python leaderboard/ensemble_tune.py
python leaderboard/slices.py
python -m pytest tests -q
jupyter lab notebooks/01_dataset.ipynb
jupyter lab notebooks/02_leaderboard.ipynb
```

The full sweep caches raw boxes under `results/preds/` (gitignored). Re-running the
evaluation after a metric change reuses those boxes and does not re-run the models.

## Documentation

| Document | What is inside |
| --- | --- |
| [docs/benchmark.md](docs/benchmark.md) | Full benchmark protocol: sources, split rules, metric definitions, all result tables, per-class detail, ensemble weights and limitations. |
| [docs/data_provenance.md](docs/data_provenance.md) | Per-source attribution: where images and boxes come from, licences, and exactly what the team changed. No image or box in the current benchmark is ours. |
| [docs/organizer_notes.md](docs/organizer_notes.md) | Organiser wording rules on data ownership and the local-detection vs external-service question. |
| [results/README.md](results/README.md) | Column-by-column description of `leaderboard.csv`, `leaderboard_hard.csv` and `leaderboard_empty.csv`. |
| [datasets/README.md](datasets/README.md) | Download, build, split and duplicate-removal rules. |
| [leaderboard/README.md](leaderboard/README.md) | Model adapters, metric code, threshold tuning, ensemble fitting and how to add a model. |
| [app/README.md](app/README.md) | PyQt product plan: single image, batch CSV, SQLite history, optional LLM card, local inference. |
| [notebooks/01_dataset.ipynb](notebooks/01_dataset.ipynb) | Executed dataset build and visual QA. |
| [notebooks/02_leaderboard.ipynb](notebooks/02_leaderboard.ipynb) | Executed leaderboard, hard-label table, empty-scene table and prediction grids. |

## Repository

```
app/            PyQt application (next stage)
datasets/       public data download, merge, split, QA
leaderboard/    model adapters, metrics, threshold tuning, ensembles
notebooks/      one notebook per stage
train/          fine-tuning scripts (next stage)
docs/           benchmark, provenance, organiser notes, task materials
data/           generated data, ignored except annotations and manifest
results/        generated metrics, ignored except the final leaderboard
tests/          metric and NMS checks
```

## Status

- [x] public data downloaded and checked
- [x] four-class benchmark with overall, hard and empty slices
- [x] evaluation harness with mAP, P/R/F1, IoU@TP/IoU@GT, ROC-AUC and count MAE
- [x] zero-shot sweep (YOLO11, RF-DETR, D-FINE, YOLO-World, Grounding DINO)
- [x] separate hard-label and empty-scene leaderboards
- [x] per-class/per-model weighted ensemble fitted on dev
- [ ] pear-specific fine-tune or dedicated pear detector
- [ ] own 200 photos (required by the hackathon)
- [ ] PyQt app with single-image and batch modes

## Data, annotation and licences

**No image or box in the current benchmark is ours.** All current images and
original boxes come from the public datasets in the table above. The team built the
protocol, the remapping, the split and the evaluation, not the photos or the
original annotation. Exact provenance is in
[docs/data_provenance.md](docs/data_provenance.md).

The hackathon's 200 own photos are not collected yet. They will live under
`data/raw/own` with source `own` and will be described separately. Only those files
may be called "our photos" and "our annotation"; public images are never moved into
`own`.

Each source licence is recorded in `docs/benchmark.md`, in
`docs/data_provenance.md` and in the annotation `info.sources` field. Organiser
wording rules and the local-detection question are in
[docs/organizer_notes.md](docs/organizer_notes.md). The product runs detection
locally; it does not call an external closed detector.
