# Hard examples and occluded scenes

The task calls out fruit that is partially hidden or obstructed. The holdout has a
fixed `occluded` sub-view, and the fine-tuning pool is enriched with hard training
images — never with holdout images.

## Holdout view

`datasets/hard_mining.py` flags a test scene as occluded when a target box overlaps
another box by IoU >= 0.30, or by >= 0.15 with high edge density inside the box
(branches/leaves in front). It writes `annotations/occluded.json`:

```
occluded test: 121 images / 583 boxes
by source: lvis 80, lakshay 21, mbkinaci 9, itsmeaman 9, gtekx9 2
```

`leaderboard/occluded_eval.py` evaluates cached predictions on this view at the
same frozen confidence threshold. It is a report-only slice: it never tunes
anything.

## Hard training pool

The same heuristic runs on `train` only. It selected **3,207 images**:

| flag | images |
| --- | ---: |
| small object | 2,384 |
| crowded (5+ boxes) | 2,306 |
| border-truncated | 2,044 |
| low contrast | 220 |
| occluded | 841 |

By source: lakshay 1,231, LVIS 752, gtekx9 601, pear640 587, mbkinaci 19,
itsmeaman 17. The list is `annotations/hard_train.json`.

## Synthetic hard copies

`datasets/synthesize_hard.py` degrades hard training images to make occlusion
explicit:

- leaf-like translucent blobs over part of a box (never the whole fruit);
- Gaussian blur;
- brightness/contrast changes;
- sensor noise;
- small cutout away from the full box.

The boxes are unchanged. Pear images get an extra copy because pear had the weakest
zero-shot AP. Copies live under `data/fruitbench/synthetic/` and are added only to
the fine-tuning train split.

## Extra public training data

`datasets/extra_train.py` adds permissively licensed sources that are not in the
benchmark holdout:

| Source | Licence | Added | Role |
| --- | --- | --- | --- |
| abrars2 / Fruit Quality Detection | Apache 2.0 | 1,968 images | apple, banana, orange boxes; guava/lime/pomegranate as negatives |
| andrewmvd / Fruit Detection | CC0 | 200 images | banana boxes; other fruits as negatives |
| pfruitlet640 | CC BY 4.0 | 1,304 images / 7,583 boxes | small, partly hidden pear fruitlets |
| james831 / Fruits Dataset | CC BY 4.0 | 1,500 images | other-fruit hard negatives |

`pfruitlet640` labels are noisy (some boxes land on leaves), so it is used only as
hard pear training data, never for evaluation.

## Fine-tuning dataset

`datasets/build_finetune.py` writes `data/finetune`:

```
train 25154 images / 145085 boxes
      apple 34719  banana 21980  orange 42845  pear 45541
      empty 10594
val    4434 images /  22875 boxes (untouched benchmark val)
```

The hard images appear twice (original + `hard_` copy) and once more as a synthetic
degraded copy. Pear is the largest class because pfruitlet640, pear640, gtekx9 and
the pear-specific synthetic copies all land here; orange is next because the
hard negatives come from other-fruit scenes. This is intentional: the previous
problem was pear/apple/orange recall, not a shortage of bananas. A 22,000-banana-box
cap drops banana-heavy LVIS images so banana does not dominate.

The holdout `test` is not in the dataset at all. `datasets/build_finetune.py` also
runs a dHash check against every holdout image and drops near-duplicates from the
fine-tune pool.

## Time-boxed subset

`datasets/build_finetune_subset.py` samples 4,200 train / 500 monitoring-val
images from the pool by source quota. It keeps the pear-heavy and synthetic
hard examples, adds other-fruit negatives and bounds the run to a few hours on
the local 6 GB GPU:

```
train 4200 images / 24 761 boxes
      pear 14 584  orange 4 409  apple 3 728  banana 2 040  empty 1 407
```

See [finetune.md](finetune.md) for the RF-DETR-M run, its evaluation and the
`rfdetr-m-ft` leaderboard entry. The subset is not used for any reported
metric except through the normal frozen-holdout runner.

## Reproduce

```bash
python datasets/hard_mining.py
python datasets/synthesize_hard.py --per-image 1
python datasets/build_finetune.py            # full 25k-image pool
python datasets/build_finetune_subset.py     # 4.2k time-boxed subset
python train/finetune_rfdetr.py --data data/finetune_sub/data.yaml \
    --epochs 4 --batch-size 2 --grad-accum 2 --img-size 512 \
    --name fruit-rfdetr-m-v2
```
