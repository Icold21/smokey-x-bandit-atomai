# Fruit Lens — photograph fruit, count it, get recipes

**How to use:** [USAGE.md](USAGE.md) · [30-second demo](docs/demo.mp4) · [Windows installer](https://github.com/Icold21/smokey-x-bandit-atomai/releases/tag/v1.1) · [Hugging Face weights](https://huggingface.co/Icold/fruit-lens-rfdetr-m)

609 local recipes · no cloud detector

Fruit Lens is a desktop app for people who cook with fruit. You open a photo,
the app finds apples, bananas, oranges and pears, counts them, and then helps you
pick a recipe from a local book. A scene can be saved to SQLite and reopened
later; a folder or CSV can be processed in batch.

On the organisers' held-out set, prediction-only at the frozen 0.41 confidence
(latency is per photo on a GTX 1660 Ti):

| View | Photos | mAP50 | mAP50:95 | Macro F1 | MAE | IoU@TP | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **all originals** | **287** | **0.763** | **0.618** | **0.721** | **0.226** | **0.915** | **92 ms** |
| no overlap, secondary | 268 | 0.761 | 0.616 | 0.714 | 0.229 | 0.913 | 92 ms |

The main score is strictly the 287 original photos. 19 of them are within 8
dHash bits of our internal pool (2 exact copies and 17 at ≤8 bits, mostly
OpenImages); excluding them leaves 268 photos, shown as the secondary row. The
difference is under 0.01 mAP, so the headline stays on all 287. `mAP50:95` is
the COCO average over IoU 0.50–0.95, not AP at 0.95; `mAP50` is AP at IoU 0.50
and `IoU@TP` is the mean IoU of matched boxes. This external check sits next to
the internal holdout, which remains the model-selection benchmark. Details:
[results/leaderboard_organizer.csv](results/leaderboard_organizer.csv).

The recipe part is a local RAG. The detected counts and your request go to a
local Ollama model, which writes a few search queries. The app then narrows the
local book with keywords and embeddings, and the model picks the recipes that
fit. The book ships with a curated Russian set plus a public-domain historical
corpus; you can also import your own PDF cookbooks.

The detector and the recipe search run on the same machine. Nothing is sent to a
closed detector or recipe API; the only downloads are public model weights on
first use.

![Fruit Lens demo — 30 seconds](docs/demo.gif)

<sub>[Open the video in the repository](docs/demo.mp4)</sub>

**At a glance**

| Surface | What the user gets |
| --- | --- |
| Single photo | boxes, class names, confidence, per-class counts |
| Recipes | free-form request, top 1–20, local RAG, own PDF import |
| KBJU | optional per-100 g card from local `qwen3.5:4b` |
| History | SQLite, survives restarts, CSV/JSON export |
| Batch | folder/CSV input, object and summary CSV, no LLM |
| CLI | `image`, `folder`, `csv`, `recipe`, `import-recipes` |

The model that ships is **rfdetr-m-ft**, a four-class RF-DETR-M fine-tune
(Apache 2.0): **0.675 mAP50_4 / 0.645 macro F1_4**, pear AP50 0.941 and 0.274
empty-scene false positives per image on the frozen holdout. The installer ships
that checkpoint and uses it automatically. On a clean checkout without the
checkpoint the app falls back to RF-DETR-S + `pearfix`, so there is still a
zero-setup path; the fine-tune is downloadable from
[Hugging Face](https://huggingface.co/Icold/fruit-lens-rfdetr-m). Details:
[Quality check](#quality-check) and [docs/finetune.md](docs/finetune.md).

A class-balanced 2-epoch variant, **rfdetr-m-bal2**, is published in the same
repository. It ties v2 on overall accuracy (0.673 mAP50_4 / 0.649 macro F1_4)
and is much stronger on the hard slice (F1_4 0.690 vs 0.570), but more than
doubles empty-scene false positives (0.671 vs 0.274 per image) and raises count
MAE (0.356 vs 0.286). The app keeps v2 as the default; bal2 is an alternative
for hard, crowded scenes (`FRUIT_MODEL=rfdetr-m-bal2`).

```bash
pip install -r requirements.txt
python -m app                 # desktop app
python -m app.cli recipe photo.jpg --query "быстрый завтрак" --top 5
python -m app.cli import-recipes book.pdf
```

For the fine-tune checkpoint:

```bash
FRUIT_MODEL=rfdetr-m-ft python -m app
# Windows PowerShell: $env:FRUIT_MODEL="rfdetr-m-ft"; python -m app
```

## Product overview

### What the user does

- **Single photo:** JPEG/PNG, boxes with class and confidence, per-class counters.
- **Recipe search:** type a request, choose 1–20 results, get cards with a reason,
  ingredient lists, steps and the book source; import a PDF cookbook. Fruit
  detected on the photo and passed to the prompt is ticked in the ingredients.
  The tab also shows the path to the recipe JSON so it can be edited by hand.
- **KBJU:** optional local card per 100 g, with source and serving basis.
- **History:** saved scenes survive restarts; export one scene or the whole history.
- **Batch:** folder or CSV → object CSV + per-image summary CSV; no LLM calls.

### Models and the pear problem

COCO detectors know apple, banana and orange but not pear, so the first benchmark
was dominated by a zero-pear gap. That gap shaped the work: we benchmarked
permissive RF-DETR, D-FINE and Grounding DINO, fine-tuned RF-DETR-M for four
classes, kept a `pearfix` crop classifier as a fallback for the zero-shot path,
and added empty-scene and hard-slice checks so the app cannot win by
hallucinating fruit. The full evidence is in [Quality check](#quality-check),
[docs/benchmark.md](docs/benchmark.md) and
[docs/pear_analysis.md](docs/pear_analysis.md).

### Fruit search pipeline (recipes)

```text
counts + user request
      → Ollama: 3–5 search queries
      → regex/stem fruit prefilter
      → TF-IDF + multilingual embeddings: top-k
      → Ollama: pick recipes and explain why
      → UI: recipe cards, ticked ingredients, steps, source
```

The library is local JSON: 33 curated Russian recipes, 576 public-domain
historical recipes with provenance, and user PDF imports. The LLM sees only the
retrieved candidates. If Ollama or the embedding checkpoint is unavailable, the
app falls back to deterministic retrieval. See [app/README.md](app/README.md).

### Application logic

The window is a coordinator, not a second pipeline. Opening a photo starts a
QThread worker; the worker returns a `SceneResult` (path, boxes, counts, model,
threshold), and the window only draws that result and keeps it in memory. Saving
a scene writes one row to SQLite: image path and thumbnail, model, threshold,
counts and boxes. The KBJU button asks a worker to call Ollama with the counts
(never the image) and caches the JSON answer in the `cards` table by fruit
counts, so the same card opens instantly next time.

Recipe search is a separate worker. The window passes the current counts and the
query; `RecipeStore` merges the curated `recipes.json`, the public-domain book
and `user_recipes.json`; a regex/stem prefilter drops recipes that do not match
the fruit, then TF-IDF and the multilingual embedding index rank the rest. Only
the top candidates go to Ollama, which writes the search queries, picks up to 20
recipes, explains the choice and translates English historical cards. Missing
ingredients are computed locally from the recipe text. If Ollama or the
embedding model is down, the same retrieval returns deterministic results, so
the recipe tab never blocks on an LLM. The JSON books stay on disk and the path
is shown in the tab, because a small local app should let you fix a recipe in a
text editor.

### Batch mode

Folder or CSV input, recursive image discovery, two CSVs: one row per object and
one summary row per image. Batch mode never calls the LLM; it is for counting and
export, not recipe search. See [app/README.md](app/README.md).

## Contents

[Usage](USAGE.md) · [Product overview](#product-overview) · [Pipeline](#pipeline) ·
[Install and run](#install-and-run) · [Project structure](#project-structure) ·
[Data](#data-and-benchmark) · [Model and training](#model-and-training) ·
[Quality check](#quality-check) · [Reproduce](#reproduce) ·
[Tests](#tests-and-checks) · [Demo and limits](#demo-and-limitations) ·
[Next steps](docs/next_steps.md) ·
[Participants and sources](#participants-and-sources) · [Submission](#submission)

## Pipeline

### Inference: what runs in the product

A single photo takes a short route. PIL opens the file and hands it to the
four-class RF-DETR-M fine-tune, which resizes the image to 576 px and predicts
boxes with class scores. The app clips each box to the image, drops boxes
smaller than a couple of pixels, runs class-wise NMS and applies the tuned
confidence threshold. The class counters are just a tally of the surviving
boxes. If the fine-tune checkpoint is missing, the fallback is RF-DETR-S
(apple, banana, orange) plus a small frozen-embedding crop classifier that
re-labels apple/pear boxes. Batch mode runs the same per-image path and writes
two CSVs; it never calls an LLM.

```text
photo / folder / CSV
        │
        ▼
RF-DETR-M fine-tune (rfdetr-m-ft, four classes, local GPU or CPU)
        │  boxes + class + confidence
        ▼
confidence 0.41 + class-wise NMS
        │
        ├─ UI: boxes, class names, confidence, per-class counts
        ├─ SQLite: date, image path/thumbnail, model, threshold, detections
        ├─ CSV/JSON: one scene or the whole history
        ├─ optional: local qwen3.5:4b → KBJU card (counts only, never the image)
        └─ optional: recipe RAG → LLM queries → hybrid top-k → LLM picks recipes

fallback when the fine-tune checkpoint is absent:
RF-DETR-S (COCO) → pearfix crop classifier (apple/pear re-labelling)
```

The detector always runs locally. The app's batch mode never calls the LLM; the
KBJU card and recipe search are optional single-scene steps. A scene is saved
before either LLM step, so a missing Ollama does not lose detections. The recipe
library is local JSON (`data/recipes/`): curated Russian cards, public-domain
historical books, and user PDF imports; the LLM only sees the retrieved
candidates, never the whole library.

### Training and evaluation: how the shipped model was produced

```text
public datasets
  → label remapping to apple/banana/orange/pear
  → duplicate removal (dHash ≤ 8) and group-aware split
  → frozen balanced holdout (2,288 images, 4,819 boxes, 453 empty, 121 occluded)
  → zero-shot benchmark (RF-DETR, D-FINE, Grounding DINO)
  → hard/occluded mining + synthetic occlusions
  → 4.2k time-boxed fine-tune subset
  → RF-DETR-M four-class fine-tune (4 epochs)
  → threshold tuned on val_tune (0.41), frozen once
  → holdout metrics, hard/empty/occluded tables, box verifier
```

Every step has a committed artifact:

| Stage | Command | Artifact |
| --- | --- | --- |
| Build benchmark | `python datasets/build.py --dedup-dist 8` | `data/fruitbench/annotations/*.json` |
| Build holdout | `python datasets/fill_holdout.py --quota 1200` | balanced `test.json` |
| Audit holdout | `python datasets/holdout_audit.py` | `holdout_audit.json` |
| Zero-shot sweep | `python leaderboard/run.py --models rfdetr-s,rfdetr-m,dfine-s,dfine-m,grounding-dino-t` | `results/leaderboard.csv` |
| Hard mining | `python datasets/hard_mining.py` | `hard_train.json`, `occluded.json` |
| Fine-tune data | `python datasets/build_finetune_subset.py` | `data/finetune_sub` |
| Fine-tune | `python train/finetune_rfdetr.py ...` | `results/train_fruit-rfdetr-m-v2.json` |
| Evaluate | `python leaderboard/run.py --models rfdetr-m-ft` | `results/rfdetr-m-ft.json` |
| Tables | `powershell -File train/rebuild_results.ps1` | `results/tables.md` |

The full commands, including the submission-set run and the box verifier, are in
[Reproduce](#reproduce) and [docs/finetune.md](docs/finetune.md).

## Install and run

### Environment

- **Tested on:** Windows 11, Python 3.11.3, NVIDIA GTX 1660 Ti (6 GB), CUDA 12.4.
- Linux and macOS are supported by PyTorch/PyQt; CPU inference works but is slower.
- A GPU is optional. Detection is always local; there is no external detector API.

### Dependencies

Core (`requirements.txt`): PyQt6 6.6.1, torch 2.6.0, torchvision 0.21.0,
transformers 4.57.6, ultralytics 8.3.67, pycocotools 2.0.10, numpy 2.4.6,
pandas 2.3.2, pillow 12.3.0, scikit-learn 1.9.1, tqdm 4.70.1, kaggle 2.2.5,
pyyaml 6.0.2, peaceofcake 0.2.0. Fine-tuning adds `requirements-train.txt`
(rfdetr 1.13.0, pytorch-lightning 2.6.6, torchmetrics 1.8.2).

### Install and start

Windows, one command (creates `.venv`, picks CUDA or CPU PyTorch, installs the
runtime requirements, checks Ollama and adds a desktop shortcut):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
.\FruitLens.bat
```

Manual install on any OS:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:       source .venv/bin/activate
pip install -r requirements-app.txt    # runtime only
# developers/benchmarks: pip install -r requirements.txt

python -m app                 # desktop app
python -m app.cli image photo.jpg
python -m app.cli folder ./photos --out ./out
python -m app.cli recipe photo.jpg --query "быстрый завтрак" --top 5
python -m app.cli import-recipes book.pdf
```

The full end-user guide is in [INSTALL.md](INSTALL.md). A prebuilt
**`FruitLens-Setup.exe`** (~119 MB bootstrapper) is attached to
[GitHub Releases](https://github.com/Icold21/smokey-x-bandit-atomai/releases);
it copies the app and checkpoint, then installs the Python dependencies on the
target machine. Build details: [packaging/README.md](packaging/README.md).

The optional KBJU card and recipe RAG need a local Ollama only:

```bash
ollama pull qwen3.5:4b
ollama serve
```

The first recipe search downloads a multilingual embedding checkpoint from
HuggingFace and caches it locally; after that the recipe path is offline. If the
checkpoint is unavailable, retrieval falls back to TF-IDF and fruit keywords.

### Weights

The four-class fine-tune is published on Hugging Face:

**https://huggingface.co/Icold/fruit-lens-rfdetr-m**

```bash
python scripts/download_weights.py                 # shipping v2 checkpoint
python scripts/download_weights.py --variant all   # v2 + balanced bal2
# Windows without activating the venv: .\scripts\download_weights.ps1
```

The script places `checkpoint_best_total.pth`, `checkpoint_best_ema.pth` and
`last_ema.pth` under `runs/rfdetr/fruit-rfdetr-m-v2/`, and refreshes
`app/assets/pearfix_emb.joblib`. Then:

```bash
FRUIT_MODEL=rfdetr-m-ft python -m app
# Windows: $env:FRUIT_MODEL="rfdetr-m-ft"; .\FruitLens.bat
```

`FruitLens.bat`, `scripts/run_windows.ps1` and the packaged `FruitLens.exe`
select the fine-tune automatically when the checkpoint is present; an explicit
`FRUIT_MODEL` still wins.

- Default app path: RF-DETR-S COCO weights are downloaded automatically by
  `peaceofcake` on first use; no manual step.
- Fine-tune metrics and the run log are in
  `results/train_fruit-rfdetr-m-v2.json`; the checkpoint itself is gitignored.
- The project runs **without retraining** on the default path. The fine-tune is
  an optional accuracy upgrade.

The first detection loads the detector weights; with the default model it also
loads the pear classifier. Model assets and the full app guide are in
[app/README.md](app/README.md).

## Project structure

```text
app/            PyQt app, CLI, SQLite history, Ollama card and recipe RAG
                app/config.py  model/threshold/env/RAG configuration
                app/db.py      SQLite scenes and cached KBJU cards
                app/recipes.py recipe store, hybrid retrieval, LLM query/rerank
                app/pdf_recipes.py PDF cookbook parser and user importer

datasets/       download, merge, split, hard mining, fine-tune builders

leaderboard/    adapters, metrics, threshold tuning, ensembles, verifier
                run.py         model sweep + threshold tuning
                eval_submission.py  submission-set evaluation

notebooks/      one notebook per stage (01, 02, 03, 04)

train/          RF-DETR fine-tuning and result-rebuild scripts

docs/           benchmark, fine-tune, provenance, organiser notes

data/           raw and generated data (mostly gitignored)
                fruitbench/annotations/  committed COCO splits and views
                recipes/                 curated + public-domain recipe books
                submission/              committed manifest and labels

results/        committed leaderboards/JSON; raw predictions gitignored

tests/          metric, holdout, submission and app checks
```

Configuration is environment-based (`app/config.py`): `FRUIT_MODEL` (defaults
to `rfdetr-m-ft` when its checkpoint exists, otherwise `rfdetr-s`),
`FRUIT_PEARFIX` (auto-off for `-ft`), `FRUIT_DB`
(`data/app/history.sqlite`), `OLLAMA_URL`, `OLLAMA_MODEL`,
`FRUIT_RECIPE_TOP_K` and `FRUIT_RECIPE_EMBEDDINGS` (set `0` for the TF-IDF
fallback). Batch output goes to `fruit_results/detections.csv` and
`detections_summary.csv`.

Dependencies: `requirements.txt` for the app and benchmark,
`requirements-train.txt` for fine-tuning. The exact tested versions are listed in
[Install and run](#install-and-run).

## Data and benchmark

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

The organisers' held-out set is 367 images: 287 original photos plus 80 augmented
copies, with 492 boxes on the originals. Every original photo contains fruit. We
never tune on it: weights, preprocessing and the confidence threshold are frozen
before it is opened. Nineteen originals overlap our internal pool by dHash, so the
headline uses the 268-photo no-overlap view. The internal benchmark remains the
model-selection proxy.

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

### Required 200-photo set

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

Segmentation metrics (mask AP, mask IoU) are **not reported**: this is a box
detection task, the annotations contain boxes and the models return boxes, so there
are no masks to score. Every "IoU" in this repository is box IoU.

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
positive means at least one target-class box in the ground truth. On the internal
holdout the negatives are 453 empty scenes against 1,835 images with fruit. It is
threshold-free and not biased by that class ratio, but it is a scene-level
diagnostic, not a box-quality metric, and the curated empty scenes can make it
optimistic for a real kitchen. The organisers' set has no empty scenes, so ROC-AUC
is not defined there. It never replaces box mAP.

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

## Model and training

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

### Fine-tune

**Approach.** Fine-tune RF-DETR-M (Apache 2.0) from the COCO checkpoint
`rfdetr-m-coco`. The classification head is re-initialised for four classes; the
rest of the 33.3M-parameter network adapts to fruit. No closed external service is
used at inference.

**Fine-tune run** (`results/train_fruit-rfdetr-m-v2.json`):

| Parameter | Value |
| --- | --- |
| Initial weights | `rfdetr-m-coco` (COCO RF-DETR-M) |
| Final weights | `runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth` |
| Data | `data/finetune_sub` (4,200 train / 500 monitoring-val) |
| Epochs | 4 |
| Batch / accumulation | 2 × 2 (effective 4) |
| Learning rate | 1e-4 |
| Training resolution | 672 px (multi-scale), 576 px inference |
| Precision / seed | AMP 16-bit / 0 |
| GPU / wall time | GTX 1660 Ti 6 GB / ~3 h 40 min |

```bash
pip install -r requirements-train.txt
python datasets/build_finetune_subset.py --images 4200 --val 500
python train/finetune_rfdetr.py \
    --model rfdetr-m-coco --data data/finetune_sub/data.yaml \
    --epochs 4 --batch-size 2 --grad-accum 2 --img-size 512 \
    --workers 2 --name fruit-rfdetr-m-v2
python leaderboard/run.py --models rfdetr-m-ft
```

The confidence threshold is tuned on `val_tune` and frozen at **0.41** for all
reported holdout numbers. The 200-photo submission-set run (8 epochs, weaker by
design) and its log are described in [docs/finetune.md](docs/finetune.md).

## Quality check

### Main benchmark: internal balanced holdout

This 2,288-image holdout is the main benchmark. The 200-photo and organiser sets
below are required secondary checks; they do not select the model.

| View | Images | Boxes | Question |
| --- | ---: | ---: | --- |
| overall | 2,288 | 4,819 | main benchmark, all scenes |
| normal | 1,429 | 2,106 | single-class, non-hard, non-empty, non-occluded |
| hard | 298 | 2,379 | small, crowded, truncated, low contrast, occluded |
| empty | 453 | 0 | false positives on scenes without target fruit |
| mixed | 31 | 222 | two or more target classes in one image |
| occluded | 121 | 583 | report-only obstructed view |

Overall frozen test, threshold tuned on `val_tune`. Here `_3` means the three
COCO classes (apple, banana, orange) and `_4` means all four classes, pear
included. `rfdetr-m-ft` is the four-class fine-tune described in
[docs/finetune.md](docs/finetune.md); it is the shipping target, while the app's
zero-setup default remains RF-DETR-S + pearfix.

| Model | conf | mAP50 | mAP50:95 | P | R | F1 | IoU@TP | IoU@GT | ROC-AUC | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.560 | 0.603 | 0.452 | 0.549 | 0.607 | 0.559 | 0.889 | 0.540 | 0.912 | 0.455 |
| ens_best_plus_pear | 0.410 | 0.586 | 0.431 | 0.643 | 0.520 | 0.568 | 0.883 | 0.460 | 0.945 | 0.343 |
| rfdetr-m-ft | 0.410 | 0.586 | 0.431 | 0.643 | 0.520 | 0.568 | 0.883 | 0.460 | 0.945 | 0.343 |
| ens_union | 0.560 | 0.585 | 0.436 | 0.519 | 0.620 | 0.562 | 0.895 | 0.555 | 0.866 | 0.453 |
| rfdetr-m-bal2 | 0.450 | 0.582 | 0.442 | 0.515 | 0.637 | 0.568 | 0.883 | 0.564 | 0.961 | 0.444 |
| rfdetr-m | 0.440 | 0.527 | 0.388 | 0.463 | 0.601 | 0.517 | 0.890 | 0.535 | 0.847 | 0.526 |
| rfdetr-s | 0.430 | 0.520 | 0.380 | 0.456 | 0.602 | 0.513 | 0.887 | 0.534 | 0.838 | 0.531 |
| dfine-m | 0.680 | 0.505 | 0.375 | 0.480 | 0.535 | 0.504 | 0.891 | 0.476 | 0.838 | 0.481 |
| grounding-dino-t | 0.390 | 0.503 | 0.389 | 0.435 | 0.603 | 0.494 | 0.899 | 0.542 | 0.790 | 0.612 |
| dfine-s | 0.620 | 0.496 | 0.370 | 0.446 | 0.577 | 0.497 | 0.890 | 0.514 | 0.812 | 0.539 |

| Model | mAP50_4 | mAP50:95_4 | Macro F1_4 | IoU@TP_4 | IoU@GT_4 | ROC-AUC_4 | Hard mAP50 | Empty FP/img | Pear AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ens_route | 0.687 | 0.519 | 0.642 | 0.887 | 0.603 | 0.922 | 0.596 | 0.868 | 0.941 |
| ens_best_plus_pear | 0.675 | 0.503 | 0.645 | 0.881 | 0.550 | 0.951 | 0.562 | 0.274 | 0.941 |
| rfdetr-m-ft | 0.675 | 0.503 | 0.645 | 0.881 | 0.550 | 0.951 | 0.562 | 0.274 | 0.941 |
| ens_union | 0.674 | 0.506 | 0.644 | 0.891 | 0.614 | 0.944 | 0.579 | 0.603 | 0.941 |
| rfdetr-m-bal2 | 0.673 | 0.509 | 0.649 | 0.880 | 0.624 | 0.956 | 0.652 | 0.671 | 0.943 |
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
| rfdetr-m-bal2 | 0.652 | 0.447 | 0.708 | 0.560 | 0.622 | 0.863 | 0.485 | 0.980 | 0.946 | 0.727 | 0.690 |
| ens_route | 0.596 | 0.410 | 0.678 | 0.459 | 0.540 | 0.875 | 0.401 | 0.937 | 1.053 | 0.683 | 0.625 |
| ens_union | 0.579 | 0.392 | 0.669 | 0.447 | 0.519 | 0.882 | 0.395 | 0.768 | 1.299 | 0.670 | 0.610 |
| ens_best_plus_pear | 0.562 | 0.370 | 0.737 | 0.365 | 0.465 | 0.857 | 0.315 | 0.945 | 1.094 | 0.657 | 0.570 |
| rfdetr-m-ft | 0.562 | 0.370 | 0.737 | 0.365 | 0.465 | 0.857 | 0.315 | 0.945 | 1.094 | 0.657 | 0.570 |
| rfdetr-m | 0.512 | 0.351 | 0.579 | 0.448 | 0.491 | 0.886 | 0.397 | 0.724 | 1.477 | 0.384 | 0.368 |
| rfdetr-s | 0.507 | 0.343 | 0.564 | 0.458 | 0.491 | 0.881 | 0.404 | 0.708 | 1.512 | 0.380 | 0.368 |
| dfine-m | 0.482 | 0.329 | 0.592 | 0.376 | 0.452 | 0.880 | 0.331 | 0.741 | 1.509 | 0.361 | 0.339 |
| dfine-s | 0.477 | 0.335 | 0.567 | 0.423 | 0.471 | 0.887 | 0.376 | 0.730 | 1.500 | 0.358 | 0.353 |
| grounding-dino-t | 0.477 | 0.356 | 0.592 | 0.460 | 0.493 | 0.896 | 0.412 | 0.674 | 1.545 | 0.358 | 0.371 |

### Empty-scene slice

The 453 empty scenes are reported separately from the detection score. The table
lists false positives at the tuned threshold, the number of clean images, the
per-class breakdown and the threshold-free max-score distribution. The full table
is [results/leaderboard_empty.csv](results/leaderboard_empty.csv).

| Model | Images | FP total | FP/img | FP rate | Images with FP | apple | banana | orange | pear | mean max score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 453 | 124 | 0.274 | 0.071 | 32 | 37 | 27 | 30 | 30 | 0.077 |
| rfdetr-m-ft+pearfix-emb | 453 | 124 | 0.274 | 0.071 | 32 | 58 | 27 | 30 | 9 | 0.077 |
| ens_route | 453 | 393 | 0.868 | 0.247 | 112 | 22 | 59 | 290 | 22 | 0.337 |
| ens_union | 453 | 273 | 0.603 | 0.172 | 78 | 83 | 24 | 144 | 22 | 0.279 |
| rfdetr-m-bal2 | 453 | 304 | 0.671 | 0.106 | 48 | 56 | 53 | 158 | 37 | 0.106 |
| rfdetr-m | 453 | 307 | 0.678 | 0.194 | 88 | 104 | 24 | 179 | 0 | 0.246 |
| rfdetr-m+pearfix-emb | 453 | 307 | 0.678 | 0.194 | 88 | 97 | 24 | 179 | 7 | 0.246 |
| ens_best_plus_pear | 453 | 124 | 0.274 | 0.071 | 32 | 37 | 27 | 30 | 30 | 0.077 |
| dfine-m | 453 | 321 | 0.709 | 0.269 | 122 | 121 | 33 | 167 | 0 | 0.404 |
| rfdetr-s | 453 | 325 | 0.717 | 0.199 | 90 | 113 | 19 | 193 | 0 | 0.248 |
| dfine-s | 453 | 504 | 1.113 | 0.342 | 155 | 206 | 59 | 239 | 0 | 0.452 |
| grounding-dino-t | 453 | 672 | 1.483 | 0.329 | 149 | 223 | 44 | 387 | 18 | 0.257 |

### Normal single-class slice

The 1,429 regular scenes contain exactly one target class and are not in the hard,
empty or occluded views. This is the clean "easy product photo" view.

| Model | mAP50_3 | mAP50_4 | Macro F1_4 | MAE_4 | Pear AP50 |
| --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 0.665 | 0.743 | 0.696 | 0.205 | 0.980 |
| rfdetr-m-ft+pearfix-emb | 0.639 | 0.711 | 0.686 | 0.214 | 0.926 |
| rfdetr-m+pearfix-emb | 0.658 | 0.579 | 0.559 | 0.327 | 0.341 |
| dfine-m+pearfix-emb | 0.666 | 0.576 | 0.566 | 0.268 | 0.306 |
| rfdetr-s+pearfix-emb | 0.650 | 0.575 | 0.557 | 0.329 | 0.351 |

### Mixed-class slice

The 31 mixed scenes contain two or more target classes in one image. mAP is high
because the boxes are clear; macro F1 is lower because the shared threshold is
conservative on multi-fruit scenes.

| Model | mAP50_3 | mAP50_4 | Macro F1_4 | MAE_4 | Pear AP50 |
| --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 0.814 | 0.854 | 0.614 | 1.032 | 0.972 |
| rfdetr-m-ft+pearfix-emb | 0.724 | 0.737 | 0.553 | 1.081 | 0.776 |
| rfdetr-m+pearfix-emb | 0.758 | 0.583 | 0.542 | 0.968 | 0.057 |
| rfdetr-m | 0.758 | 0.569 | 0.502 | 1.000 | 0.000 |
| rfdetr-s | 0.710 | 0.533 | 0.478 | 0.944 | 0.000 |

### Occluded view

The 121-image occluded sub-view (partially hidden fruit, other boxes in front) is
report-only: nothing is tuned on it. `rfdetr-m-ft` keeps the best four-class AP
and the best pear AP under occlusion.

| Model | conf | mAP50_3 | mAP50_4 | Macro F1_4 | Pear AP50 |
| --- | --- | --- | --- | --- | --- |
| rfdetr-m-ft | 0.410 | 0.504 | 0.524 | 0.449 | 0.584 |
| rfdetr-m+pearfix-emb | 0.440 | 0.542 | 0.491 | 0.478 | 0.337 |
| dfine-s+pearfix-emb | 0.620 | 0.499 | 0.478 | 0.468 | 0.416 |
| rfdetr-m-ft+pearfix-emb | 0.410 | 0.495 | 0.477 | 0.453 | 0.424 |
| rfdetr-s+pearfix-emb | 0.430 | 0.520 | 0.474 | 0.498 | 0.337 |
| rfdetr-m | 0.440 | 0.538 | 0.403 | 0.359 | 0.000 |

### What the numbers say

The four-class fine-tune is the clear winner: **0.675 mAP50_4**, **0.645 macro
F1_4**, **MAE 0.286**, **0.941 pear AP50** and **0.274 empty FP/img**. It beats the best
two-stage pipeline (RF-DETR-S + pearfix: 0.501 / 0.541) by a wide margin and is
also the best single model on the hard slice (0.657 mAP50_4, F1 0.570) and under
occlusion (0.524 mAP50_4, pear AP 0.584). Pear was the blocker for every
zero-shot model; the fine-tune moves its AP50 from 0 (closed-set) or 0.35
(two-stage pearfix) to 0.94.

`ens_route` has the highest four-class mAP50 (0.687) because it can pick a
different detector per class, including the fine-tune pear head. Its macro F1
(0.642) is a hair below the single fine-tune (0.645), and it is more complex to
ship; treat it as an upper bound on routing, not the product model.

The remaining weak class is **orange** (F1 0.416, AP50 0.424). Orange is the
smallest-object class in the holdout (46% of boxes under 2% of the image), and
it is the main source of empty-scene false positives. Banana, apple and pear are
all above 0.60 AP50. Per-class confidence thresholds would add a further +0.012
macro F1_4 (0.645 → 0.657) but break the single-threshold protocol used across
the leaderboard, so they are kept as a product option, not a reported number.

Hard F1_3 is lower than the overall F1 because one global threshold is tuned on
the overall `val_tune` distribution; hard mAP is the threshold-free number to
compare. The four-class hard F1_4 is 0.570.

### Ensembles

Two meaningful offline ensembles are kept in the same table:

- per-class route: use the best member per class by per-class F1 on `val_tune`;
- union + NMS: merge the strongest base models, class-wise NMS at IoU 0.50;
- best base model + the best pear source (`ens_best_plus_pear`). When the best
  pear source is the fine-tune itself, this row reduces to the fine-tune and is
  kept only for transparency.

Post-process rows (`+pearfix-emb`, `+boxverifier`) are valid members: they carry
remapped category ids and a full four-class score. Before that change the
ensembles looked at base detectors only and their pear AP was 0.

The route ensemble wins the four-class mAP because it can pick a different
detector per class, including the fine-tune pear head. With one shared threshold
its macro F1 is still slightly below the single fine-tune, and shipping it would
add routing complexity for a 0.012 mAP gain. A weighted ensemble was prototyped
in `ensemble_tune.py` but is not in the shipping table: the coordinate-ascent
search was too slow to finish reliably overnight, and the fine-tune already
dominates every four-class view.

### Secondary check: required 200-photo set

The task also requires a separate 200-photo set with a 150/50 split. It is in
`data/submission` (40 empty frames overall, class minimums met) and is built from
public sources with attribution; it is not claimed as our own capture. Every row
of `data/submission/manifest.csv` names the source and licence. The shipping model
was not trained on this set.

| Split | Images | Boxes | mAP50 | mAP50:95 | Macro P | Macro R | Macro F1 | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 50 | 296 | 0.280 | 0.171 | 0.764 | 0.318 | 0.422 | 0.89 |

Per class (`MAE` is the mean absolute count error per image for that class):

| Class | Boxes | P | R | F1 | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| apple | 125 | 0.731 | 0.608 | 0.664 | 0.74 |
| banana | 31 | 0.833 | 0.323 | 0.465 | 0.46 |
| orange | 93 | 0.857 | 0.194 | 0.316 | 1.48 |
| pear | 47 | 0.636 | 0.149 | 0.241 | 0.88 |

The 50-frame validation part is too small for model comparison — 296 boxes,
including only 31 banana and 47 pear — so it is reported only because the task
requires a separate own-data check. Model selection uses the holdout above.

```bash
python leaderboard/eval_submission.py --model rfdetr-m-ft --split val
```

The result is `results/submission_val_rfdetr-m-ft.json`. The separate 8-epoch run
on the 150-frame train part is `results/train_submission-rfdetr-m.json` plus its
log; its own 50-frame validation peaks at 0.146 mAP50. That model is not shipped —
it exists to satisfy the "at least one training run on the set" requirement and to
document the pipeline on a deliberately small sample.

### Organizer set

The organisers' held-out archive (`to_test.rar`) is COCO detection data: 367
images, 626 boxes, four classes. It is 287 original photos plus 80 augmented
copies. The archive's own `info.augmentation.split_note` says to evaluate on the
original, unaugmented images, so the primary view excludes every `aug_*` file;
those copies duplicate their parents and are not part of the headline number.

The run is prediction-only: the `rfdetr-m-ft` checkpoint, NMS and the confidence
threshold **0.41** were frozen before the set was opened. Nothing is trained,
threshold-searched or hand-corrected on it. Reference annotations:
`annotations.json`, SHA-256
`c09e18bd015249651243c29e314e30f2c95c75c4097cf7d9ca35d99816dce8a6`.

| Model | View | Photos | Boxes | mAP50 | mAP50:95 | P | R | Macro F1 | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rfdetr-m-ft | all originals | 287 | 492 | 0.763 | 0.618 | 0.765 | 0.699 | 0.721 | 0.226 |
| rfdetr-m-ft | no overlap | 268 | 450 | 0.761 | 0.616 | 0.757 | 0.694 | 0.714 | 0.229 |

Per class (`AP50` is COCO AP at IoU 0.50; `F1`/`MAE`/`IoU@TP` at the 0.41 working
point). The main score is all 287 originals; the no-overlap view is the secondary
check after dropping 19 dHash matches:

| View | Class | Boxes | AP50 | P | R | F1 | MAE | IoU@TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all originals | apple | 132 | 0.796 | 0.671 | 0.742 | 0.705 | 0.272 | 0.890 |
| all originals | banana | 123 | 0.971 | 0.885 | 0.935 | 0.909 | 0.073 | 0.920 |
| all originals | orange | 102 | 0.823 | 0.903 | 0.549 | 0.683 | 0.181 | 0.938 |
| all originals | pear | 135 | 0.460 | 0.602 | 0.570 | 0.586 | 0.380 | 0.911 |
| no overlap | apple | 116 | 0.800 | 0.654 | 0.733 | 0.691 | 0.276 | 0.888 |
| no overlap | banana | 115 | 0.977 | 0.885 | 0.939 | 0.911 | 0.071 | 0.919 |
| no overlap | orange | 84 | 0.804 | 0.882 | 0.536 | 0.667 | 0.168 | 0.935 |
| no overlap | pear | 135 | 0.464 | 0.606 | 0.570 | 0.588 | 0.403 | 0.911 |

The organiser archive reuses public OpenImages images that also sit in our pool:
dHash finds 2 exact copies and 19 photos within 8 bits across
train/val/dev/test. The committed `results/organizer_overlap.json` lists every
match and the affected split. Excluding those 19 leaves the 268-photo secondary
row above; the difference is under 0.01 mAP, and the main score stays on all 287
originals.

The organiser view is easier than the balanced holdout: 199 of 287 photos contain
one box, every image has fruit, and there are no empty scenes. That is why mAP is
higher than on the internal benchmark and why ROC-AUC and empty-scene false
positives are not defined here. Pear remains the weak class (AP50 0.464); the
internal holdout's 0.941 is orchard/table pear scenes, not pear in any context.
Latency is 92 ms per photo on a GTX 1660 Ti; the 12 MP originals include JPEG
decode, while the internal 61 ms figure is dominated by 576 px inference.

Reproduce (the archive is downloaded separately and is not committed):

```bash
python leaderboard/eval_organizer.py --data /path/to/to_test \
    --model rfdetr-m-ft --write
```

`results/leaderboard_organizer.csv` is the source of the table above and
`results/organizer_rfdetr-m-ft.json` keeps the per-class blocks and protocol.

## Reproduce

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
# optional experiments (reported, not in the shipping table)
python leaderboard/box_verifier.py build
python leaderboard/box_verifier.py embed
python leaderboard/box_verifier.py train
python leaderboard/box_verifier.py evaluate --model rfdetr-m
python leaderboard/eval_submission.py --model rfdetr-m-ft --split val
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
| rfdetr-m-bal2 | 0.687 | 0.533 | 0.484 | 0.893 | 0.758 | 0.550 | 0.439 | 0.943 |
| ens_route | 0.658 | 0.568 | 0.450 | 0.892 | 0.719 | 0.621 | 0.468 | 0.941 |
| ens_union | 0.566 | 0.649 | 0.470 | 0.892 | 0.608 | 0.683 | 0.464 | 0.941 |
| rfdetr-m | 0.499 | 0.599 | 0.453 | 0 | 0.531 | 0.618 | 0.432 | 0 |
| rfdetr-s | 0.487 | 0.605 | 0.446 | 0 | 0.513 | 0.618 | 0.430 | 0 |
| dfine-m | 0.415 | 0.618 | 0.479 | 0 | 0.426 | 0.621 | 0.468 | 0 |
| grounding-dino-t | 0.504 | 0.590 | 0.388 | 0.005 | 0.610 | 0.593 | 0.304 | 0 |
| dfine-s | 0.454 | 0.581 | 0.456 | 0 | 0.453 | 0.594 | 0.441 | 0 |

## Tests and checks

Run the full suite:

```bash
python -m pytest tests -q
# 30 passed in ~6 s
```

| Test file | What it checks |
| --- | --- |
| `tests/test_metrics.py` | IoU, NMS, per-class P/R/F1, AP and MAE on hand-built cases |
| `tests/test_holdout.py` | test is disjoint from train/val/dev; hard/empty/val_tune are sub-views; dHash audit has no distance ≤ 8 |
| `tests/test_submission.py` | 200 photos, 150/50 split, 40 empty frames, per-class minimums |
| `tests/test_app.py` | pipeline NMS/counts, SQLite history round-trip, batch CSV, KBJU JSON parsing, offscreen UI shell |
| `tests/test_recipes.py` | recipe corpus, fruit prefilter, TF-IDF retrieval, missing-ingredient logic, fake-LLM RAG, PDF import |

Additional checks that are not unit tests:

- `datasets/holdout_audit.py` writes `annotations/holdout_audit.json`: 0 filename
  and group overlap, minimum dHash distance 10 across 44.8M comparisons;
- `leaderboard/eval_submission.py` re-runs the shipping model on the 200-photo
  validation part and writes `results/submission_val_rfdetr-m-ft.json`;
- the CLI smoke run in [Demo and limitations](#demo-and-limitations) exercises the
  real checkpoint end to end.

## Demo and limitations

The desktop window (Russian UI): image preview with boxes, per-class counters,
detection table, and the optional KBJU panel.

![Application window](docs/app_screenshot.png)

The recipe tab uses the same single-image counts. Ollama generates search queries,
the hybrid index retrieves candidates from the local recipe book, and the LLM
returns the best matches with a reason; fruit detected and passed to the prompt
is ticked in each ingredient list:

![Recipe tab](docs/recipe_screenshot.png)

Detection examples at the frozen threshold 0.41, produced by `rfdetr-m-ft` on four
held-out test scenes:

![Four detection examples](docs/demo_detection.jpg)

A real CLI run (two bananas in one photo):

```bash
FRUIT_MODEL=rfdetr-m-ft python -m app.cli image photo.jpg
```

```text
apple: 0  banana: 2  orange: 0  pear: 0
banana 0.979 [1.94, 22.36, 626.23, 395.32]
banana 0.870 [6.91, 390.72, 623.7, 617.22]
```

The recipe path from the CLI:

```bash
FRUIT_MODEL=rfdetr-m-ft python -m app.cli recipe photo.jpg \
    --query "быстрый завтрак без духовки" --top 3
```

**Known limitations**

- Orange is the weakest class (F1 0.416, AP50 0.424); small and tightly packed
  oranges are the main failure mode and the main source of empty-scene false
  positives.
- Pear AP50 0.94 is driven by orchard/table scenes from gtekx9 and pear640. The
  handful of LVIS pear boxes are still near zero, so "pear in any context" is not
  solved.
- The model is trained on public data, not on the organisers' hidden set. A scene
  with unusual lighting, packaging or a different fruit variety can fail.
- One global threshold is used for everything. Per-class thresholds add +0.012
  macro F1 on the fine-tune but would break comparability; they are a product
  option, not a reported result.
- The 200-photo set is public data with attribution (allowed by the organisers'
  clarification), not team-captured photos; it is not presented as our own.
- Latency (61 ms/image) is measured on a GTX 1660 Ti and is not comparable across
  machines.
- Recipe RAG depends on retrieval: a good recipe outside the top-k is never shown
  to the LLM. The model's "why" field is advisory and should be checked by the
  user.
- The embedding checkpoint is downloaded on first recipe search. If that download
  is unavailable, the TF-IDF fallback is weaker on paraphrases.

Concrete failure cases, hard training images and occluded scenes are analysed in
[docs/hard_examples.md](docs/hard_examples.md); the pear/apple confusion is broken
down in [docs/pear_analysis.md](docs/pear_analysis.md).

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
| [results/README.md](results/README.md) | Column-by-column description of the overall, normal, hard, empty, mixed and occluded leaderboards. |
| [datasets/README.md](datasets/README.md) | Download, build, split, duplicate-removal and hard-example rules. |
| [leaderboard/README.md](leaderboard/README.md) | Model adapters, metric code, threshold tuning, ensembles, the box verifier and how to add a model. |
| [app/README.md](app/README.md) | PyQt app: single image, batch folder/CSV, SQLite history, optional local Ollama card, recipe RAG, configuration and limits. |
| [data/recipes/recipes.json](data/recipes/recipes.json) | Curated team-authored fruit recipe book used by the local RAG. |
| [data/recipes/recipes_public_domain.json](data/recipes/recipes_public_domain.json) | 576 historical public-domain fruit recipes with source title, year and URL. |
| [docs/next_steps.md](docs/next_steps.md) | Optional extra epoch and other post-deadline improvements. |
| [Hugging Face weights](https://huggingface.co/Icold/fruit-lens-rfdetr-m) | Four-class RF-DETR-M fine-tune checkpoints, model card and direct downloads. |
| [INSTALL.md](INSTALL.md) | End-user install guide, Ollama setup, weight download and troubleshooting. |
| [scripts/install_windows.ps1](scripts/install_windows.ps1) | One-command Windows setup: venv, PyTorch, requirements, shortcut. |
| [packaging/](packaging) · [installer/](installer) | Bootstrapper installer (Inno Setup) and experimental PyInstaller build. |
| [notebooks/01_dataset.ipynb](notebooks/01_dataset.ipynb) | Executed dataset build and visual QA. |
| [notebooks/02_leaderboard.ipynb](notebooks/02_leaderboard.ipynb) | Executed leaderboard, hard-label table, empty-scene table and prediction grids. |
| [notebooks/03_finetune.ipynb](notebooks/03_finetune.ipynb) | Fine-tune notes: data inspection, training command and holdout comparison (not executed; the run log and metrics are committed). |
| [notebooks/04_pear_classifier.ipynb](notebooks/04_pear_classifier.ipynb) | Executed pear-rescue baseline: frozen-embedding and statistical crop classifiers, plus the detector+postprocess comparison. |
| [train/README.md](train/README.md) | RF-DETR fine-tuning, hard-pool building and the exact training command. |

## Participants and sources

**Participation:** two participants, GitHub `Icold21` and `zhekren`. `Icold21`
led the benchmark protocol, data selection/remapping, split and dHash audit, the
zero-shot and fine-tune runs, the PyQt app, tests and documentation. `zhekren`
contributed to the product idea, the recipe library and the user-facing review.

**External components:** RF-DETR / D-FINE / Grounding DINO / OWLv2 weights and code
(Apache 2.0), PyTorch, torchvision, transformers, peaceofcake, PyQt6, pycocotools,
scikit-learn, Ollama (`qwen3.5:4b` for the optional card). No external closed
detector is used at inference.

**Data:** no image or box in the current benchmark is ours. All current images and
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

**Recipe books:** the 33 curated cards in `data/recipes/recipes.json` are
team-authored. The 576 historical cards in
`data/recipes/recipes_public_domain.json` come from the
[Open Recipe Archive](https://github.com/AdamBouhmad/open-recipe-archive)
(public-domain cookbooks); each card keeps `source_title`, `source_year`,
`source_url` and `license`. User PDF imports are written to the gitignored
`data/recipes/user_recipes.json` and are not redistributed.

## Submission

- **Frozen version:** git tag **`v1.0`** (the tag points at the commit that
  contains this README). The working tree contains the same code, results and
  configuration used for the reported runs.
- **Weights:** the shipping fine-tune is
  `runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth`, excluded from git
  because of its size. It is rebuilt exactly by the command in
  [Model and training](#model-and-training) and logged in
  `results/train_fruit-rfdetr-m-v2.json`. The app's default path (RF-DETR-S) needs
  no manual weights: they are fetched automatically. The project therefore starts
  without retraining.
- **Results:** `results/leaderboard*.csv`, `results/tables.md`, the per-model JSON
  files and `results/submission_val_rfdetr-m-ft.json`.
- **Presentation and run artifacts:** the slide deck and the organiser-run
  predictions are submitted through the organisers' disk form; this repository is
  the code, data split, weights recipe and evidence behind them.
