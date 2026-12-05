# Next steps

## Training budget and the bal2 result

Two runs are complete:

- `fruit-rfdetr-m-v2` — 4 epochs on the expanded pool; the shipping default;
- `fruit-rfdetr-m-bal2` — 2 epochs on the class-balanced subset.

On the frozen holdout `v2` remains the default:

| Model | mAP50_4 | Macro F1_4 | MAE | Hard F1_4 | Empty FP/img |
| --- | --- | --- | --- | --- | --- |
| `rfdetr-m-ft` (v2) | **0.675** | 0.645 | **0.286** | 0.570 | **0.274** |
| `rfdetr-m-bal2` | 0.673 | **0.649** | 0.356 | **0.690** | 0.671 |

`bal2` is a hard-scene specialist: it ties overall accuracy and is much better
on the hard slice and pear, but more than doubles empty-scene false positives
and raises count MAE. It is published as `bal2/` on Hugging Face and selectable
with `FRUIT_MODEL=rfdetr-m-bal2`; it is not the product default.

A third epoch from scratch would take about 2 h 45 min and is not justified by
this result. A better follow-up is per-slice routing or a separate empty-scene
rejector, not another blind epoch. If a resume path is added to
`train/finetune_rfdetr.py`, a single extra epoch from the 2-epoch checkpoint
would take about 55 min.

## If another run is attempted

Do not start a 3-epoch run from scratch after the evaluation window. If a
resume path is added, one extra epoch from the 2-epoch checkpoint is the
sensible experiment. Before changing the app default:

- [ ] balanced subset still has 25% per class and 1,200 empty scenes;
- [ ] `datasets/check_holdout_overlap.py --subset data/finetune_bal8k` reports
      0 exact and 0 dHash matches;
- [ ] current checkpoint and its result JSON are backed up;
- [ ] evaluate on the main holdout, hard/empty/mixed views and the 200-photo set;
- [ ] compare empty-scene false positives, not only mAP.

## Packaging and release

- Build `dist/FruitLens` with `scripts/build_installer.ps1`.
- Build `dist/FruitLens-Setup.exe` with `-MakeSetup` (Inno Setup 6).
- Attach the portable folder or the setup executable to a GitHub Release; do not
  commit multi-GB binaries to git.
- Include the winning checkpoint in the portable build if it is small enough and
  the licence allows redistribution.

## Other post-deadline items

- Add more public-domain cookbooks to `datasets/import_public_recipes.py`.
- Improve the PDF parser for two-column and illustrated cookbooks.
- Add a small UI for editing/deleting imported user recipes.
- Add a recipe-detail view with print/export.
- Consider a per-class threshold as a product option; do not mix it into the
  single-threshold leaderboard.
