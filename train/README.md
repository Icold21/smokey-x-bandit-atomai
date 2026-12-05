# Fine-tuning

Zero-shot results decide the architecture; this folder holds the RF-DETR runs.

**Result: four-class RF-DETR-M, Apache 2.0.** It scores **0.675 mAP50_4 /
0.645 macro F1_4** on the frozen holdout, with pear AP50 0.941 and 0.27
empty-scene false positives per image. Details: [docs/finetune.md](../docs/finetune.md).

YOLO11m / YOLO-World are benchmark-only because of their AGPL/GPL-family licence.

## Pipeline

1. `datasets/hard_mining.py` + `datasets/synthesize_hard.py` build the hard pool;
   `datasets/build_finetune.py` writes `data/finetune` with extra public sources,
   hard duplicates and synthetic occlusions. `test` is the holdout and is
   physically absent; `dev` is reserved for ensemble weights.
2. `datasets/build_finetune_subset.py` samples a time-boxed, pear-heavy subset
   (`data/finetune_sub`). The full pool is ~6 h per epoch on the local 6 GB GPU.
3. `datasets/build_submission.py` writes the required 200-photo set from the
   internal train pool only.
4. Fine-tune RF-DETR-M on four classes (672 px training, 576 px inference,
   AMP/Lightning).
5. Tune the confidence threshold on `val_tune`, freeze it, evaluate on the
   untouched holdout through `leaderboard/run.py --models rfdetr-m-ft`.

## Commands

```bash
pip install -r requirements-train.txt
# Windows PowerShell: Rich validation tables need UTF-8 output.
# $env:PYTHONUTF8=1; $env:PYTHONIOENCODING="utf-8"

python datasets/build_submission.py
python train/finetune_rfdetr.py --data data/submission/data.yaml \
    --epochs 8 --batch-size 2 --grad-accum 2 --img-size 512 \
    --name submission-rfdetr-m

python datasets/hard_mining.py
python datasets/synthesize_hard.py --per-image 1
python datasets/build_finetune.py
python datasets/build_finetune_subset.py
python train/finetune_rfdetr.py --data data/finetune_sub/data.yaml \
    --epochs 4 --batch-size 2 --grad-accum 2 --img-size 512 \
    --name fruit-rfdetr-m-v2

python leaderboard/run.py --models rfdetr-m-ft
powershell -ExecutionPolicy Bypass -File train/rebuild_results.ps1
```

`train/finetune_rfdetr.py` writes `results/train_<name>.json` with the arguments,
timestamps, output directory and checkpoint paths. Weights and `runs/` are
gitignored; the JSON log is committed. `leaderboard/models.py` resolves
`rfdetr-m-ft` to the newest `checkpoint_best_total.pth` (or `checkpoint_best_ema.pth`)
under `runs/rfdetr/fruit-rfdetr-m-v2`.

## Submission set

The 200-photo set satisfies the task minimums and its 8-epoch run is kept in
`results/train_submission-rfdetr-m.json` plus the log. Its 50-image validation
peaks at 0.146 mAP50, which is expected with 150 training frames; it demonstrates
the required pipeline, while the shipping model uses the larger expanded pool.

The photos may be public with attribution; personal capture is optional. If the
team does capture its own, they go to `data/raw/own/images` and
`data/raw/own/labels` in YOLO format and `datasets/build.py` adds them to `train`.

`train/finetune_yolo.py` is kept for reference and for the benchmark-only YOLO
baseline; it is not part of the commercial plan.
