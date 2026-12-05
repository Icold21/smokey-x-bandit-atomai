"""Kaggle commit kernel: balanced four-class RF-DETR-M fine-tune.

The balanced dataset is uploaded as `icold21/fruit-finetune-bal`. The public
repository provides the trainer; the dataset provides images/labels only.
"""
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path("/kaggle/working/repo")
DATA_ROOT = Path("/kaggle/input/fruit-finetune-bal")
WORK_DATA = Path("/kaggle/working/finetune_bal")
NAME = "fruit-rfdetr-m-bal"

PACKAGES = [
    "peaceofcake",
    "rfdetr[train]>=1.13.0",
    "torchmetrics[detection]>=1.8.2,<1.9.0",
    "hotcoco>=1.2.1,<1.3",
    "ultrafast-pycocotools>=0.1.13,<0.2",
    "vernier>=0.6.0,<0.7",
    "torch-hungarian>=0.1.0,<0.2.0",
    "simplejpeg>=1.9,<2",
    "pytorch-lightning>=2.6,<3",
]


def run(cmd, **kwargs):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def main():
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

    if not REPO.exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/Icold21/smokey-x-bandit-atomai.git", str(REPO)])
    run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], env=env)

    WORK_DATA.mkdir(parents=True, exist_ok=True)
    for name in ("images.zip", "labels.zip"):
        archive = DATA_ROOT / name
        if archive.exists():
            run(["unzip", "-q", "-o", str(archive), "-d", str(WORK_DATA)])
    if not (WORK_DATA / "images" / "train").exists():
        # Dataset may already be mounted as a directory tree.
        for sub in ("images", "labels"):
            src = DATA_ROOT / sub
            if src.exists():
                shutil.copytree(src, WORK_DATA / sub, dirs_exist_ok=True)
    if not (WORK_DATA / "images" / "train").exists():
        raise RuntimeError("dataset layout not recognised under " + str(DATA_ROOT))

    (WORK_DATA / "data.yaml").write_text(
        f"path: {WORK_DATA.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names: [apple, banana, orange, pear]\n", encoding="utf-8")

    # Guard against mounting the old pear-heavy version by accident.
    counts = Counter()
    images = 0
    for path in (WORK_DATA / "labels" / "train").glob("*.txt"):
        images += 1
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                counts[int(parts[0])] += 1
    total = sum(counts.values())
    shares = {c: counts[c] / total for c in range(4)}
    print("train images", images, "boxes", dict(counts),
          "shares", {k: round(v, 3) for k, v in shares.items()}, flush=True)
    if images < 3500 or total < 25000:
        raise RuntimeError("unexpectedly small training set")
    if any(not 0.22 <= shares[c] <= 0.28 for c in range(4)):
        raise RuntimeError(f"class balance check failed: {shares}")

    run([
        sys.executable, str(REPO / "train" / "finetune_rfdetr.py"),
        "--model", "rfdetr-m-coco",
        "--data", str(WORK_DATA / "data.yaml"),
        "--epochs", "4",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--img-size", "512",
        "--workers", "2",
        "--seed", "0",
        "--name", NAME,
    ], cwd=REPO, env=env)

    run_dir = REPO / "runs" / "rfdetr" / NAME
    best = run_dir / "checkpoint_best_total.pth"
    if best.exists():
        shutil.copy2(best, Path("/kaggle/working/checkpoint_best_total.pth"))
    log = REPO / "results" / f"train_{NAME}.json"
    if log.exists():
        shutil.copy2(log, Path("/kaggle/working/train_result.json"))
        print(log.read_text(encoding="utf-8"))
    print("done", sorted(p.name for p in run_dir.glob("*")), flush=True)


if __name__ == "__main__":
    main()
