# Fine-tuning (next stage)

Zero-shot results decide the architecture; this folder will hold the training runs.

Planned baseline:

1. export `data/fruitbench` to YOLO format with the same `train`/`val` split;
2. fine-tune YOLO11m on four classes, 640 px, AMP, early stopping on val mAP50;
3. tune the confidence threshold on `val`, freeze it, evaluate on the untouched `test`;
4. save weights, config, training log and the exact command in `README.md`.

If time allows, repeat with RF-DETR or D-FINE. Both are stronger on COCO but need an
extra install and a longer run on a 6 GB GPU. The comparison must use the same split
and the same threshold rule.

The hackathon also requires at least one training run on the team's own photos.
Those photos go to `data/raw/own/images` and `data/raw/own/labels` in YOLO format;
`datasets/build.py` picks them up automatically and adds them to `train`.
