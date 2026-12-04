# Fruit detection benchmark

Hackathon project for detecting four fruit classes in photos: **apple, banana, orange, pear**.
The final deliverable is a PyQt app with instant single-image prediction and batch
CSV/folder processing, but this repository starts with the part that decides which
model is worth shipping: a reproducible open-model leaderboard.

The organisers' hidden test is 100 photos, 20 of them without fruit, at least 50
instances per class. Metrics are mAP50, mAP50:95, per-class precision/recall/F1,
macro F1 and mean absolute count error. The threshold and weights have to be frozen
before that set is opened, so all comparisons here follow the same rule: tune the
confidence threshold on `val`, freeze it, then touch `test` once.

## Why the benchmark is not just COCO

COCO has apple, banana and orange, but no pear. That single fact splits the model
zoo into two groups:

- closed-set COCO detectors (YOLO11, RT-DETR, D-FINE, RF-DETR) can output three
  classes out of the box and need fine-tuning for pear;
- open-vocabulary detectors (YOLO-World, Grounding DINO, OWLv2) can be prompted
  with all four class names and need no training, but usually lose box quality.

The leaderboard reports a common three-class score for every model and a four-class
score for the open-vocabulary ones. Comparing a three-class model with a four-class
model on four-class mAP would just measure the missing pear head, not detection
quality.

## Data

The benchmark is built from public datasets with permissive licences. Links and
attribution are kept in `data/fruitbench/annotations/*.json` and in the table below.

| Source | Classes used | Licence | Role |
| --- | --- | --- | --- |
| Fruit Images for Object Detection (Kaggle, mbkinaci) | apple, banana, orange | CC0 | starter-style photos, official train/test split |
| Fruit Object Detection (Kaggle, gtekx9) | apple, pear | MIT | market and tabletop scenes |
| Pear640 (Kaggle, projectlzp201910094) | pear | CC BY 4.0 | orchard pears, small test slice |
| Fruit Detection YOLO (Kaggle, itsmeaman03) | apple, banana, orange | Apache 2.0 | optional training data |

COCO val2017 was planned as an additional apple/banana/orange slice. The official
S3 mirror was throttled to a few bytes per second during the build, so it is
optional in `datasets/download.py` and not required by the notebooks.

Build rules:

- one COCO-style annotation file per split, four fixed category ids;
- test images that are near-duplicates of train/val are removed with a perceptual
  hash;
- pear640 is split by capture group, not by frame, so neighbouring orchard frames
  do not land on both sides;
- images with tangerines or lemons are excluded from the apple/pear slices instead
  of being silently mapped to orange.

## Models

The first zero-shot run covers five open models, each with its native preprocessing:

| Key | Model | Family | Zero-shot classes |
| --- | --- | --- | --- |
| `yolo11m` | YOLO11m | CNN, Ultralytics | apple, banana, orange |
| `rtdetr-l` | RT-DETR-L | transformer, Ultralytics | apple, banana, orange |
| `yoloworld-s` | YOLO-World-S | open-vocabulary YOLO | all four |
| `grounding-dino-t` | Grounding DINO Tiny | open-vocabulary DETR | all four |
| `owlv2-b` | OWLv2 Base | open-vocabulary ViT | all four |

D-FINE and RF-DETR are the next candidates once the harness is stable. They are
stronger on COCO, but both need an extra install step and a fine-tuning run to
cover pear.

## Run

```bash
pip install -r requirements.txt
python datasets/download.py          # add --coco if the mirror is fast for you
python datasets/build.py
jupyter lab notebooks/01_dataset.ipynb
jupyter lab notebooks/02_leaderboard.ipynb
```

The notebooks are deliberately thin: they call the scripts in `datasets/` and
`leaderboard/` and visualise the result. The scripts are the source of truth.

For a quick leaderboard smoke test:

```bash
python leaderboard/run.py --models yolo11m --limit 40
```

A full run writes `results/leaderboard.csv`, one JSON per model with per-class
metrics, and cached raw predictions under `results/preds/`.

## Layout

```
datasets/       download, merge, deduplicate, QA
leaderboard/    model adapters, COCO metrics, threshold tuning, run script
notebooks/      one notebook per stage: dataset, leaderboard, fine-tuning
app/            PyQt application (next stage)
train/          fine-tuning scripts (next stage)
data/           generated data, ignored except annotations and manifest
results/        generated metrics, ignored except the final leaderboard
```

## Current status

- [x] public data downloaded and inspected
- [x] unified four-class benchmark builder
- [x] COCO mAP + per-class P/R/F1 + count MAE
- [x] five zero-shot adapters
- [ ] full zero-shot run on the frozen test split
- [ ] fine-tuned YOLO11m / RF-DETR baseline
- [ ] PyQt app with single-image and batch CSV modes

## Notes

The app will use the same detector interface as the leaderboard, so switching from
a zero-shot model to the fine-tuned one is a config change, not a rewrite. The
planned PyQt flow is: open one image or a folder/CSV of paths, show boxes and
per-class counts immediately, save the scene to SQLite, export CSV/JSON, and keep
history across restarts.
