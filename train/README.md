# Fine-tuning

Zero-shot results decide the architecture; this folder holds the training runs.

Baseline:

1. `datasets/export_yolo.py` writes `data/fruitbench/yolo` with the same
   `train`/`val` split; `dev` is intentionally excluded;
2. fine-tune YOLO11m on four classes, 640 px, AMP, early stopping on val mAP50;
3. tune the confidence threshold on `val_tune`, freeze it, evaluate on the
   untouched `test` through `leaderboard/run.py`;
4. keep the weights, config, training log and the exact command in the run JSON.

```bash
python datasets/export_yolo.py
python train/finetune_yolo.py --epochs 20 --batch 8 --name fruit-yolo11m
python leaderboard/run.py --models yolo11m-ft
```

`train/finetune_yolo.py` writes `results/train_<name>.json` with the arguments,
val mAP50/mAP50:95, timestamps and the path to `best.pt`. Weights and `runs/` are
gitignored; the JSON log is committed.

If time allows, repeat with RF-DETR or D-FINE. Both are stronger on COCO but need
an extra install and a longer run on a 6 GB GPU. The comparison must use the same
split and the same threshold rule.

The hackathon also requires at least one training run on the team's own photos.
Those photos go to `data/raw/own/images` and `data/raw/own/labels` in YOLO format;
`datasets/build.py` picks them up automatically and adds them to `train`.
