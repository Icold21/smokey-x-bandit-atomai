# Internal benchmark

This note describes the internal leaderboard used to choose the detector for the
PyQt app. It is not a product feature. The benchmark is frozen so that model
comparisons stay honest while the app is being built.

## Target

Four classes: apple, banana, orange, pear. The organisers' hidden set is 100 photos,
20 without fruit, at least 50 instances per class. Reported metrics are mAP50,
mAP50:95, per-class precision/recall/F1, macro F1 and mean absolute count error.
Weights, preprocessing and the confidence threshold must be fixed before that set
is opened.

The app will run on the participant's machine, so the practical limit is a 6 GB
laptop GPU. A model that wins by 0.3 mAP but cannot run in the app is not useful.

## Why not just COCO

COCO has apple, banana and orange, but no pear. This splits the candidates:

- closed-set COCO detectors (YOLO11, RF-DETR, D-FINE, RT-DETR) output three classes
  zero-shot and need fine-tuning to add pear;
- open-vocabulary detectors (YOLO-World, Grounding DINO, OWLv2) accept the four
  class names as prompts and need no training, but usually lose box quality.

The leaderboard therefore reports a common three-class score for every model and a
four-class score for open-vocabulary models. Comparing a three-class model with a
four-class model on four-class mAP would measure the missing pear head, not the
detector.

## Data

| Source | Classes used | Licence | Role |
| --- | --- | --- | --- |
| [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) | apple, banana, orange | CC0 | starter-style photos, official split |
| [Fruit Object Detection](https://www.kaggle.com/datasets/gtekx9/fruit-object-detection) | apple, pear | MIT | market and tabletop scenes |
| [Pear640](https://www.kaggle.com/datasets/projectlzp201910094/pear640) | pear | CC BY 4.0 | orchard pears, small test slice |
| [COCO val2017](https://cocodataset.org/#detection-2017) | apple, banana, orange | CC BY 4.0 annotations | optional extra slice |

COCO val2017 was planned as a statistically stronger apple/banana/orange slice. The
official S3 mirror was throttled to a few bytes per second during the build, so the
download is optional and the current benchmark does not depend on it. A fast mirror
or a Roboflow export can be added later without changing the evaluation code.

Build rules:

- one COCO-style annotation file per split, fixed category ids 0 apple, 1 banana,
  2 orange, 3 pear;
- test images that are near-duplicates of train/val are removed with a 256-bit
  dHash; the threshold is deliberately low because product photos on white
  backgrounds can look similar without being copies;
- pear640 is split by capture group, not by frame, so neighbouring orchard frames
  do not land on both sides;
- gtekx9 images are kept only if all labels are a subset of apple/pear; tangerines
  and lemons are not silently mapped to orange;
- the team's own photos go to `data/raw/own/images` and `labels` and become part of
  train, never part of the frozen test.

Current split sizes:

```
train 1540 images 11527 boxes  apple 1617  banana 155  orange 117  pear 9638
val    165 images  1144 boxes  apple  283  banana  14  orange  23  pear  824
test   548 images  1814 boxes  apple  745  banana  40  orange  42  pear  987
       +120 negative images with no target fruit
```

Pear dominates because orchard images contain many small fruits. Banana and orange
are the weakest part of the benchmark; the per-class numbers for them are noisy and
should not be over-interpreted.

## Hard and empty slices

Overall mAP hides two product risks: difficult photos and false positives on scenes
without fruit. Both are tracked as fixed sub-views of the same test split.

`hard.json` is a heuristic slice: an image is hard when at least two of these hold:
small object (area under 2% or short side under 24 px), five or more instances,
a box touching the image border, or low brightness/contrast. The threshold is still
tuned on `val`, never on this slice.

`empty.json` contains images with no apple/banana/orange/pear annotation. Most are
gtekx9 validation/test frames with other fruits (tangerine, durian, dragon fruit),
so they are hard negatives, not blank walls. This measures the false-positive rate
that matters for the 20 empty photos in the organisers' set.

Leaderboard columns:

- `mAP50_3`, `macro_f1_3`, `mae_3`: overall frozen test;
- `mAP50_hard`, `macro_f1_hard`, `mae_hard`: hard slice;
- `empty_fp_per_image`, `empty_fp_rate`: false positives on negative scenes.

Fine-tuning is not assumed. If the best zero-shot model is already good on the main
slice but loses on hard/empty, that is the signal to fine-tune or add a small
embedding-based "no fruit" filter.

A cheap empty-scene filter is the next experiment: take the detector's pooled image
embedding (or even the max box score), fit a tiny logistic regression on own empty
photos, and veto the whole image when the score is low. It must be evaluated on the
same `empty.json` and on the main slice, because a veto that removes real fruit is
worse than a few false positives.



## Protocol

1. Run every model once per split at a low confidence floor and cache raw boxes.
2. Tune one global confidence threshold on `val` by macro F1.
3. Freeze the threshold, apply it to `test` once.
4. Report mAP50 / mAP50:95 (pycocotools), per-class P/R/F1 at IoU 0.5, macro F1 and
   count MAE.

Each adapter keeps its native preprocessing. Forcing a shared resize would measure
the harness, not the model. Grounding DINO and OWLv2 also keep their native text
prompt/query handling.

The primary ranking metric is `mAP50_3` on apple/banana/orange. `mAP50_4`,
`macro_f1_4` and `pear_AP50` are reported for open-vocabulary models only.

## Candidates

The list is based on public COCO and RF100-VL results plus practical installability
on a 6 GB GPU:

| Model | Why it is here | Licence |
| --- | --- | --- |
| RF-DETR | current SOTA real-time detector, strong transfer on RF100-VL | Apache 2.0 |
| D-FINE | strong real-time detector, clean COCO numbers | Apache 2.0 |
| YOLO11m | fast, easy to fine-tune, strong baseline | AGPL-3.0 |
| YOLO-World-L | open-vocabulary, four classes zero-shot | GPL/AGPL family |
| Grounding DINO Tiny | open-vocabulary, good zero-shot boxes | Apache 2.0 |
| OWLv2 Base | open-vocabulary ViT, different failure modes | Apache 2.0 |

RT-DETR-L was tried through Ultralytics 8.3.67 and produced wrong classes and
normalised boxes even on the standard bus image, so it is excluded until the
integration is fixed. It is not the strongest candidate anyway.

## Ensembles

Once single models are measured, add several ensemble rows to the same leaderboard:

- per-class router: use the best model per class by per-class AP/F1;
- closed + open: YOLO/RF-DETR for apple/banana/orange, open-vocabulary model only
  for pear;
- union + NMS: merge two or three closed-set models, class-wise NMS at IoU 0.5;
- weighted box fusion if simple NMS shows a real gain.

Ensembles must use the same `val`/`test` split and the same threshold rule. Add them
as `ens_*` rows in `results/leaderboard.csv`; do not tune on test.

## Current results

Zero-shot, frozen test, threshold tuned on val:

| Model | conf | mAP50_3 | mAP50:95_3 | macro F1_3 | mAP50_hard | empty FP/img | pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO-World-L | 0.31 | 0.501 | 0.308 | 0.750 | 0.532 | 2.57 | 0.013 |
| RF-DETR-M | 0.36 | 0.483 | 0.296 | 0.706 | 0.389 | 1.67 | — |
| D-FINE-M | 0.52 | 0.464 | 0.293 | 0.667 | 0.327 | 2.15 | — |
| RF-DETR-S | 0.36 | 0.463 | 0.296 | 0.684 | 0.405 | 1.61 | — |
| YOLO11m | 0.27 | 0.438 | 0.265 | 0.649 | 0.430 | 1.88 | — |
| D-FINE-S | 0.50 | 0.401 | 0.261 | 0.656 | 0.345 | 3.16 | — |

YOLO-World-L is the surprise: prompted with four class names, it wins the common
three-class score, macro F1 and the hard slice. It is also the only model that
outputs pear at all, but pear AP50 is 0.013 — effectively unusable. RF-DETR-M is
the best closed-set model overall and has a much lower empty-scene FP rate than
YOLO-World-L. YOLO11m is smaller and faster, and still wins the hard slice over
both RF-DETR sizes.

Preliminary ensembles built from cached boxes:

| Ensemble | mAP50_3 | macro F1_3 | mAP50_hard | empty FP/img | pear AP50 |
| --- | --- | --- | --- | --- | --- |
| per-class route | 0.407 | 0.721 | 0.296 | 1.73 | 0.001 |
| best closed + open pear | 0.430 | 0.706 | 0.348 | 1.67 | 0.001 |
| closed union + NMS | 0.425 | 0.682 | 0.325 | 2.73 | 0.001 |

No ensemble beats YOLO-World-L on the common classes. The route improves the
empty-scene FP rate and count MAE but loses mAP and hard-slice accuracy. Ensembles
stay in the harness because a better pear branch could change the picture; they are
not the product choice yet.

Per-class AP50 for YOLO-World-L: apple 0.749, banana 0.540, orange 0.215. Orange is
the weak spot for every model, and the test slice has only 42 orange boxes, so treat
that number carefully.


## Reproduce

```bash
python datasets/download.py
python datasets/build.py
python leaderboard/run.py --models yolo11m,rtdetr-l,yoloworld-s,grounding-dino-t,owlv2-b
```

`leaderboard/run.py` writes `results/leaderboard.csv`, one JSON per model with
per-class metrics, and cached raw boxes under `results/preds/`.
