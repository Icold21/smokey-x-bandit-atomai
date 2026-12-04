"""Fine-tune YOLO11m on the four-class benchmark and log the run.

`dev` is not in the YOLO export, so the run cannot see the split used for
ensemble weights. The untouched `test` split is only used afterwards by
`leaderboard/run.py`.

Usage:
  python train/finetune_yolo.py --epochs 20 --batch 8
  python train/finetune_yolo.py --data data/submission/yolo/data.yaml --name submission
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11m.pt")
    p.add_argument("--data", default=str(ROOT / "data" / "fruitbench" / "yolo" / "data.yaml"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="0")
    p.add_argument("--name", default="fruit-yolo11m")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    t0 = datetime.now(timezone.utc)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        amp=True,
        exist_ok=True,
        plots=True,
        verbose=True,
        val=True,
    )
    metrics = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                        device=args.device, split="val")
    best = ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    row = dict(
        name=args.name,
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        started=t0.isoformat(),
        finished=datetime.now(timezone.utc).isoformat(),
        best_weights=str(best.relative_to(ROOT)) if best.exists() else None,
        val_mAP50=float(metrics.box.map50),
        val_mAP50_95=float(metrics.box.map),
        class_names=[str(n) for n in metrics.names.values()],
    )
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"train_{args.name}.json"
    json.dump(row, open(out, "w"), indent=1)
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    sys.exit(main())
