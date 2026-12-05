# Next steps

## Training budget

The shipped balanced run is deliberately time-boxed to **2 epochs** on
`data/finetune_bal8k` so the checkpoint, evaluation and packaging finish well
before the **21:00** deadline. The original budget was 4 epochs; the earlier
4-epoch run took 3 h 40 min on the GTX 1660 Ti, so one epoch is about 55 min.

A third epoch from scratch (`--epochs 3`) would take roughly 2 h 45 min. It is
only worth starting if there are at least three hours left **and** the current
2-epoch result has already been evaluated and backed up. Do not queue it after
the evaluation window: there would be no time to compare and roll back.

If a resume path is added to `train/finetune_rfdetr.py`, a single extra epoch
from the 2-epoch checkpoint would take about 55 min and is the better option.

## If an extra epoch is run

```bash
python train/finetune_rfdetr.py \
    --model rfdetr-m-coco \
    --data data/finetune_bal8k/data.yaml \
    --epochs 3 --batch-size 2 --grad-accum 2 --img-size 512 \
    --workers 2 --seed 0 --name fruit-rfdetr-m-bal3
```

This is a 3-epoch run from the same balanced data, not a new dataset and not a
change to the holdout.

Checklist before starting:

- [ ] balanced subset still has 25% per class and 1,200 empty scenes;
- [ ] `datasets/check_holdout_overlap.py --subset data/finetune_bal8k` reports
      0 exact and 0 dHash matches;
- [ ] current checkpoint and its result JSON are backed up;
- [ ] enough disk for one more run directory;
- [ ] after training: evaluate on the main holdout, hard/empty/mixed views and the
      200-photo set before changing the app default.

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
