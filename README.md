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

## How the model is chosen

The product needs one detector that is accurate on the four classes and fast enough
on a normal laptop GPU. To choose it we run an internal leaderboard of open models
on a frozen four-class benchmark.

This is an intermediate step, not the product. The benchmark exists because COCO
has no pear class, and because zero-shot and fine-tuned models are not directly
comparable without a shared protocol. Details, data sources and current numbers
are in [docs/benchmark.md](docs/benchmark.md).

Short version: closed-set COCO detectors cover apple/banana/orange and need
fine-tuning for pear; open-vocabulary models cover all four without training but
usually have weaker boxes. We compare them on common classes, then pick the best
per-class combination or a small ensemble if it actually helps.

## Repository

```
app/            PyQt application (next stage)
datasets/       public data download, merge, split, QA
leaderboard/    model adapters, metrics, threshold tuning, ensembles
notebooks/      one notebook per stage
train/          fine-tuning scripts (next stage)
docs/           benchmark notes and task materials
data/           generated data, ignored except annotations and manifest
results/        generated metrics, ignored except the final leaderboard
```

## Run

```bash
pip install -r requirements.txt
python datasets/download.py
python datasets/build.py
jupyter lab notebooks/01_dataset.ipynb
```

The app entry point will be `python app/main.py` once the PyQt stage is in place.

## Status

- [x] public data downloaded and checked
- [x] four-class benchmark with overall, hard and empty slices
- [x] evaluation harness and zero-shot sweep (YOLO11, RF-DETR, D-FINE, YOLO-World, Grounding DINO)
- [x] first ensembles; union improves F1/empty FP but not mAP
- [ ] optional OWLv2 / YOLO-World-S comparison
- [ ] pear-specific fine-tune or dedicated pear detector
- [ ] PyQt app with single-image and batch modes

Current zero-shot numbers are in [docs/benchmark.md](docs/benchmark.md). The short
version: Grounding DINO-T is the most accurate single model but is slow; YOLO-World-L
is close and much faster; RF-DETR-M is the best closed-set model and the cleanest on
empty scenes. Pear zero-shot is close to useless for every model (AP50 0.002-0.013).
That points to a pear-specific fix (fine-tune or a dedicated detector), not
fine-tuning all four classes.

## Data and licences

Public datasets are used only for training and internal evaluation. Each source is
listed with its licence in `docs/benchmark.md` and in the benchmark annotation
files. The team's own photos are kept separately under `data/raw/own` and are
described in the README when they are added. We do not present public images as
our own capture.
