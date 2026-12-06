# Leaderboard harness

`models.py` contains thin adapters. Every adapter exposes the same method:

```python
predict(path, conf) -> [{"box": [x1, y1, x2, y2], "score": float, "label": str}, ...]
```

Boxes are in original image pixels and labels are the four benchmark names. Each
model keeps its own preprocessing: Ultralytics letterboxing, Grounding DINO text
prompt, OWLv2 query list. Do not force a shared resize; that would measure the
harness instead of the model.

`run.py`:

1. runs each model once per split at a low confidence floor and caches raw boxes;
2. tunes one confidence threshold on `val_tune` by macro F1 (`val` without the
   banana-heavy LVIS validation slice);
3. applies the frozen threshold to `test`;
4. also caches `dev` predictions, used only by the ensemble fitter;
5. writes `results/leaderboard.csv` and `results/<model>.json`.

The same threshold is reused on two fixed sub-views of `test`: `hard.json` for
small/crowded/low-contrast images and `empty.json` for scenes without target fruit.
These give the hard-slice mAP and the empty-scene false-positive rate.

`evaluate.py` reports the task metrics plus diagnostics:

- COCO mAP50, mAP50:95, AP75, AP90;
- per-class precision, recall, F1 at IoU 0.50, plus macro F1;
- mean IoU of true-positive matches, so box quality is visible separately from
  detection quality;
- image-level ROC-AUC for fruit scene vs empty/other-fruit scene;
- count MAE and empty-scene false positives per image.

`ensembles.py` builds per-class routing and NMS unions from cached boxes; members
are selected on `val_tune` and post-process rows are valid members.
`ensemble_tune.py` fits per-class, per-model weights on `dev` by coordinate ascent
on AP50; it is prototyped but not part of the shipping table.
`box_verifier.py` trains the five-class crop verifier and writes `+boxverifier`
JSON rows (kept out of the shipping CSV). `slices.py` reads the per-model JSONs and writes the hard-label and
empty-scene leaderboards separately, and `occluded_eval.py` writes the report-only
occluded view, so those questions are not mixed into one number. All of them are
deliberately offline: no model is re-run and no threshold is tuned on test.

`pear_classifier.py` is the pear post-processor. `build` exports every apple/pear
box as a 160 px crop, `embed` extracts a frozen ResNet18 embedding, `stats` builds
a colour/texture baseline, `train` fits logistic regression on `train` and checks
AUC on `val`, and `postprocess` tunes one pear-probability threshold on `val_tune`,
re-labels existing apple/pear boxes on `test`, and writes a `+pearfix-*` row. It
cannot add boxes, so it repairs the class head, not recall.

`pear_analysis.py` diagnoses pear without re-running a model: class-agnostic
coverage at IoU 0.50 versus pear-only coverage, plus pear boxes placed on images
with no pear GT. `tables.py` renders the Markdown tables from the result CSVs so
the docs and the leaderboard cannot drift apart.

The primary comparison is `mAP50_3` (apple, banana, orange) because every model
supports those classes. `mAP50_4` and the four-class macro F1 include pear; for
closed-set COCO models the pear head is missing, so pear AP/F1 are 0. This makes
the four-class number honest rather than silently averaging three classes.

`MODELS` carries a `commercial` flag. Ultralytics YOLO/YOLO-World are
AGPL/GPL-family and cannot ship inside a closed product, so they are benchmark-only:
`run.py` records the flag, `ensembles.py`/`ensemble_tune.py` never select them, and
`tables.py` filters them out of every shipping table.

`models.py` also registers `rfdetr-m-ft`, the four-class RF-DETR-M fine-tune. It
resolves the newest `checkpoint_best_total.pth` (or `checkpoint_best_ema.pth`)
under `runs/rfdetr/fruit-rfdetr-m-v2` and maps class ids 0–3 straight through, so
the standard runner and all tables work unchanged.

`eval_organizer.py` is the prediction-only pass on the organisers' COCO archive.
It skips the 80 `aug_*` copies, reads the threshold frozen in
`results/<model>.json`, and writes `results/organizer_<model>.json` plus
`results/leaderboard_organizer.csv`. `--clean` drops organiser photos whose dHash
is within 8 bits of an internal benchmark image (the list in
`results/organizer_overlap.json`, produced by `organizer_overlap.py`) and writes
only the secondary `organizer_clean_<model>.json`; the leaderboard row stays on
all 287 originals. This matters because the organiser archive reuses OpenImages
photos that also occur in our pool.

Adding a model:

1. add an entry to `MODELS` in `models.py`;
2. implement a small adapter class if the family is new;
3. run `python leaderboard/run.py --models <key>`.

Keep the confidence floor and the threshold grid fixed when comparing numbers.
