# Next steps

## Optional extra fine-tune epoch

The shipped balanced run is deliberately time-boxed to **2 epochs** so the
checkpoint is ready well before the 19:30 deadline. The original budget was
4 epochs, and the earlier 4-epoch run took 3 h 40 min on the GTX 1660 Ti.

If the product, documentation and evaluation are complete before the defence and
the local GPU is free, run one extra epoch as a controlled middle ground:

```bash
python train/finetune_rfdetr.py \
    --model rfdetr-m-coco \
    --data data/finetune_bal8k/data.yaml \
    --epochs 3 --batch-size 2 --grad-accum 2 --img-size 512 \
    --workers 2 --seed 0 --name fruit-rfdetr-m-bal3
```

This is a 3-epoch run from the same balanced data, not a new dataset and not a
change to the holdout. The extra epoch adds roughly 55 minutes. Do not start it
unless there is enough time to evaluate the result and roll back to
`fruit-rfdetr-m-bal2` if it is worse.

Checklist before starting:

- [ ] balanced subset still has 25% per class and 1,200 empty scenes;
- [ ] `datasets/check_holdout_overlap.py --subset data/finetune_bal8k` reports
      0 exact and 0 dHash matches;
- [ ] current checkpoint and its result JSON are backed up;
- [ ] enough disk for one more run directory;
- [ ] after training: evaluate on the main holdout, hard/empty/mixed views and the
      200-photo set before changing the app default.

## Other post-deadline items

- Add more public-domain cookbooks to `datasets/import_public_recipes.py`.
- Improve the PDF parser for two-column and illustrated cookbooks.
- Add a small UI for editing/deleting imported user recipes.
- Add a recipe-detail view with print/export.
- Consider a per-class threshold as a product option; do not mix it into the
  single-threshold leaderboard.
