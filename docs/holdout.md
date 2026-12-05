# Holdout and leakage control

The benchmark has one frozen evaluation set, `test`. Nothing that can change a
model is fitted on it: not weights, not early stopping, not the confidence
threshold, not ensemble weights.

## What is held out

```
test 2288 images 4819 boxes  apple 1210  banana 1200  orange 1201  pear 1208
     (453 of these are empty scenes with no target fruit)
     hard slice: 298 images; occluded slice: 121 images
```

Every class has ~1,200 boxes, so a per-class score is not dominated by whichever
source happened to be pear-heavy. `hard.json` and `empty.json` are fixed sub-views
of the same holdout.

## How it was balanced

`datasets/fill_holdout.py` starts from the 21,856-image pool and **moves whole
groups from train to test** until each class reaches 1,200 boxes. No image and no
box is deleted, so the total stays the same; only the split assignment changes.

A candidate group is rejected if any of its images is within 8 bits of any image
left in train/val/dev, or of another test image, in 256-bit dHash space. This is
the same duplicate policy as the original build, applied to the balancing step.
It matters: the first balancing pass without this filter pulled a copy of a dev
image into test at distance 5, which would have inflated the score silently.

## Audit

`datasets/holdout_audit.py` re-checks the result and writes
`data/fruitbench/annotations/holdout_audit.json`:

| Check | Result |
| --- | --- |
| file-name overlap test vs train/val/dev | 0 / 0 / 0 |
| `(source, group)` overlap test vs train/val/dev | 0 / 0 / 0 |
| `hard`/`empty` are sub-views of test | yes / yes |
| `val_tune` is a sub-view of val | yes |
| minimum dHash distance test vs rest | 10 bits |
| test images within 8 bits of another split | 0 |
| test images within 12 bits of another split | 5 (distance 10–12) |

`tests/test_holdout.py` fails the suite if the audit finds a file overlap, a group
overlap, or any test image within 8 bits of another split.

The five images at distance 10–12 are kept deliberately: the threshold is 8, and
raising it would start dropping genuinely different product photos that share a
plain background.

## What is not held out

- `train` is the fine-tuning pool and the source of the 200-photo submission set.
- `val_tune` (2,357 images, `val` without LVIS) selects the confidence threshold.
- `dev` (1,769 images) fits the per-class ensemble weights.
- Full `val` is used only by the fine-tuning early-stopping loop; it never touches
  test.

The holdout mixes the official source test splits with groups promoted from train
to reach the class quotas. It is an internal proxy for the organisers' hidden set,
not a claim about that hidden set.

## Reproduce

```bash
python datasets/fill_holdout.py --quota 1200
python datasets/holdout_audit.py
python -m pytest tests/test_holdout.py -q
```
