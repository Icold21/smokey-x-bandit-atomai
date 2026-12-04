# Fine-tuning

Zero-shot results decide the architecture; this folder holds the training runs.

**Shipping candidate: RF-DETR-M (Apache 2.0).** It is the strongest permissively
licensed closed-set detector in the leaderboard, so a four-class adaptation can
actually be shipped. YOLO11m / YOLO-World are benchmark-only because of their
AGPL/GPL-family licence.

Baseline:

1. `datasets/hard_mining.py` + `datasets/synthesize_hard.py` build the hard pool;
   `datasets/build_finetune.py` writes `data/finetune` with extra public sources,
   hard duplicates and synthetic occlusions. `test` is the holdout and is
   physically absent; `dev` is reserved for ensemble weights.
2. `datasets/build_submission.py` writes the 200-photo set from the internal train
   pool only.
3. fine-tune RF-DETR-M on four classes, 576 px, AMP/Lightning, early stopping;
4. tune the confidence threshold on `val_tune`, freeze it, evaluate on the
   untouched holdout through `leaderboard/run.py`.

```bash
python datasets/build_submission.py
python train/finetune_rfdetr.py --data data/submission/data.yaml \
    --epochs 40 --batch-size 2 --grad-accum 4 --name submission-rfdetr-m
python datasets/build_finetune.py
python train/finetune_rfdetr.py --data data/finetune/data.yaml \
    --epochs 6 --batch-size 2 --grad-accum 4 --name fruit-rfdetr-m
python leaderboard/run.py --models rfdetr-m-ft
```

`train/finetune_rfdetr.py` writes `results/train_<name>.json` with the arguments,
timestamps, output directory and checkpoint paths. Weights and `runs/` are
gitignored; the JSON log is committed.

`train/finetune_yolo.py` is kept for reference and for the benchmark-only YOLO
baseline, but it is not part of the commercial plan.

The hackathon also requires at least one training run on the team's own photos.
Those photos go to `data/raw/own/images` and `data/raw/own/labels` in YOLO format;
`datasets/build.py` picks them up automatically and adds them to `train`.
