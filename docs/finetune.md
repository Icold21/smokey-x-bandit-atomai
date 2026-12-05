# Four-class fine-tune

Before the fine-tune, the best commercial pipeline was RF-DETR-S + `pearfix`
(two stages: COCO detector, then a crop classifier that rescues pear). The
alternative is to teach the detector the fourth class directly. RF-DETR is
Apache 2.0, so the result is shippable, and it now wins on every four-class view.

## Why RF-DETR-M

RF-DETR is the strongest permissively licensed closed-set detector in the
benchmark and it fine-tunes cleanly from COCO. YOLO11 / YOLO-World are AGPL/GPL
and stay out of the commercial table, so they are not candidates even though
they train faster.

## Data

Training uses `data/finetune_sub`, a class-aware subset of the expanded
fine-tune pool (`docs/hard_examples.md`):

```
train 4200 images / 24 761 boxes
      pear 14 584  (pfruitlet640, pear640, gtekx9, synthetic)
      orange 4 409
      apple 3 728
      banana 2 040
      empty 1 407
val    500 images /  2 500 boxes (monitoring only)
```

The full pool is 25k images and would take ~6 h per epoch on the 6 GB local
GPU, so the subset keeps the hard/pear-heavy part and bounds the run to a few
hours. It is sampled by source quota (`datasets/build_finetune_subset.py`),
never from the benchmark `test` split.

The local validation slice is only for watching convergence. Every reported
number comes from the frozen balanced holdout through the normal
`leaderboard/run.py` path.

## Training

```bash
pip install -r requirements-train.txt
# Windows PowerShell: Rich validation tables need UTF-8 output.
# $env:PYTHONUTF8=1; $env:PYTHONIOENCODING="utf-8"

python datasets/build_finetune_subset.py --images 4200 --val 500
python train/finetune_rfdetr.py \
    --model rfdetr-m-coco \
    --data data/finetune_sub/data.yaml \
    --epochs 4 --batch-size 2 --grad-accum 2 --lr 1e-4 \
    --workers 2 --img-size 512 \
    --name fruit-rfdetr-m-v2
```

Notes:

- the COCO classification head is re-initialised to four classes, so a short
  schedule is enough only because the backbone already knows objects;
- `--img-size 512` lowers the multi-scale training resolution from 736 to 672
  and keeps the run inside 6 GB;
- `pear` is deliberately the largest class: it is the class with the lowest
  AP and the main reason for the two-stage `pearfix` workaround.

## Result

The four-epoch run finished in ~3h40m on a GTX 1660 Ti. Local monitoring-val
(500 images, mixed sources) improved every epoch:

| epoch | mAP50 | mAP50:95 | F1 |
| ---: | ---: | ---: | ---: |
| 1 | 0.442 | 0.282 | 0.475 |
| 2 | 0.534 | 0.344 | 0.551 |
| 3 | 0.569 | 0.371 | 0.595 |
| 4 | 0.559 | 0.366 | 0.580 |

Frozen balanced holdout, threshold tuned on `val_tune`:

| Model | mAP50_3 | mAP50_4 | macro F1_4 | pear AP50 | pear F1 | empty FP/img | latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rfdetr-s + pearfix | 0.550 | 0.501 | 0.541 | 0.354 | 0.529 | 0.717 | 71 ms + crop step |
| **rfdetr-m-ft** | **0.586** | **0.675** | **0.645** | **0.941** | **0.877** | **0.274** | 61 ms |

Per class: apple AP50 0.719, banana 0.614, orange 0.424, pear 0.941. Orange is
the remaining weak class; it is also the smallest-object class in the holdout.

Pear AP is dominated by the two pear sources in the holdout: gtekx9 (751 boxes,
AP50 0.977) and pear640 (452 boxes, 0.936). The 5 LVIS pear boxes are still near
zero, so the number means "orchard/table pear scenes", not "pear in any
context". The holdout audit still holds: 0 filename/group overlap and 0 dHash
distances <= 8 against the fine-tune pool.

The hard slice improves from 0.504 to 0.657 mAP50_4 (F1_4 0.285 → 0.353), and
the occluded view from 0.491 to 0.524 mAP50_4 (pear AP 0.337 → 0.584).

Applying the old `pearfix` crop classifier on top of the fine-tune makes it
worse (0.647 mAP50_4, pear AP 0.908): the detector already has a pear head, so
the two-stage rescue is no longer needed. The fine-tune is the shipping target;
`pearfix` remains the best zero-training fallback and the app's default.

## Evaluate

`leaderboard/models.py` registers `rfdetr-m-ft`, which resolves the newest
`checkpoint_best_total.pth` (or `checkpoint_best_ema.pth`) under
`runs/rfdetr/fruit-rfdetr-m-v2` and maps class ids 0–3 to
apple/banana/orange/pear. The standard runner then tunes the confidence on
`val_tune`, evaluates on the balanced holdout and writes a leaderboard row:

```bash
python leaderboard/run.py --models rfdetr-m-ft
python leaderboard/slices.py
python leaderboard/occluded_eval.py
python leaderboard/tables.py
python -m pytest tests -q
```

Do not apply `pearfix` to `rfdetr-m-ft`: it lowers mAP50_4 from 0.675 to 0.647
(see the Result section).
