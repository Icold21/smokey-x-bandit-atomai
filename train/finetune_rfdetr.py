"""Fine-tune RF-DETR-M (Apache 2.0) on a YOLO-format dataset.

RF-DETR is the strongest permissively licensed closed-set detector in the
leaderboard, so it is the shipping candidate for a four-class adaptation. The
wrapper comes from `peaceofcake`; the actual trainer is `rfdetr` + Lightning.

Usage:
  python train/finetune_rfdetr.py --data data/submission/data.yaml --epochs 30
  python train/finetune_rfdetr.py --data data/fruitbench/yolo/data.yaml --epochs 10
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
    p.add_argument("--model", default="rfdetr-m-coco")
    p.add_argument("--data", default=str(ROOT / "data" / "submission" / "data.yaml"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--img-size", type=int, default=None,
                   help="override the multi-scale training resolution (default 736)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="submission-rfdetr-m")
    args = p.parse_args()

    from peaceofcake import RFDETR

    out_dir = ROOT / "runs" / "rfdetr" / args.name
    model = RFDETR(args.model)
    t0 = datetime.now(timezone.utc)
    extra = {"img_size": args.img_size} if args.img_size else {}
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        num_workers=args.workers,
        seed=args.seed,
        output_dir=str(out_dir),
        **extra,
    )
    checkpoints = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.pth")
                         if str(out_dir.name) in str(p))
    row = dict(
        name=args.name, model=args.model, data=args.data, epochs=args.epochs,
        batch_size=args.batch_size, grad_accum_steps=args.grad_accum, lr=args.lr,
        img_size=args.img_size, seed=args.seed, started=t0.isoformat(),
        finished=datetime.now(timezone.utc).isoformat(),
        output_dir=str(out_dir.relative_to(ROOT)), checkpoints=checkpoints,
    )
    RESULTS.mkdir(exist_ok=True)
    json.dump(row, open(RESULTS / f"train_{args.name}.json", "w"), indent=1)
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    sys.exit(main())
