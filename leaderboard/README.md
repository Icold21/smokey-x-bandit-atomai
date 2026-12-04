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
2. tunes one confidence threshold on `val` by macro F1;
3. applies the frozen threshold to `test`;
4. writes `results/leaderboard.csv` and `results/<model>.json`.

The same threshold is reused on two fixed sub-views of `test`: `hard.json` for
small/crowded/low-contrast images and `empty.json` for scenes without target fruit.
These give the hard-slice mAP and the empty-scene false-positive rate.

`ensembles.py` builds per-class routing and NMS unions from the cached boxes. It is
deliberately offline: no model is re-run and no threshold is tuned on test.

The primary comparison is `mAP50_3` (apple, banana, orange) because every model
supports those classes. `mAP50_4`, `macro_f1_4` and `pear_AP50` are reported for
open-vocabulary models; closed-set COCO models cannot output pear zero-shot.

Adding a model:

1. add an entry to `MODELS` in `models.py`;
2. implement a small adapter class if the family is new;
3. run `python leaderboard/run.py --models <key>`.

Keep the confidence floor and the threshold grid fixed when comparing numbers.
