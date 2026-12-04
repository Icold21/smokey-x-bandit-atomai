"""Download public datasets used by the fruit detection benchmark.

Only the small, relevant downloads are automated. All sources are public and
licensed for reuse; see README.md for links and attribution.
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

KAGGLE = {
    "mbkinaci/fruit-images-for-object-detection": "mbkinaci",
    "gtekx9/fruit-object-detection": "gtekx9",
    "projectlzp201910094/pear640": "pear640",
    "itsmeaman03/fruit-detection-yolo": "itsmeaman03",
    "afsananadia/fruits-images-dataset-object-detection": "afsananadia",
    "lakshaytyagi01/fruit-detection": "lakshaytyagi01",
    "henningheyen/lvis-fruits-and-vegetables-dataset": "lvis_fruits",
}

COCO = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def kaggle_download(ref: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    marker = out / ".done"
    ready = marker.exists() or any((out / n).exists() for n in (
        "images", "train_zip", "annotations", "fruit-detection-dataset",
        "Train File", "Test File", "Fruits-detection", "LVIS_Fruits_And_Vegetables",
    ))
    if ready:
        print(f"skip {ref} (already extracted)")
        return
    print(f"download {ref}")
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", ref, "--unzip", "-p", str(out)]
    subprocess.run(cmd, check=True)
    marker.touch()


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def coco_download() -> None:
    out = RAW / "coco"
    out.mkdir(parents=True, exist_ok=True)
    for name, url in COCO.items():
        fetch(url, out / name)
    # val2017 images are enough for the benchmark; annotations are read from the zip.
    if not (out / "val2017").exists():
        print("extract val2017")
        with zipfile.ZipFile(out / "val2017.zip") as zf:
            zf.extractall(out)
    ann = out / "annotations" / "instances_val2017.json"
    if not ann.exists():
        print("extract instances_val2017.json")
        ann.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out / "annotations_trainval2017.zip") as zf:
            with zf.open("annotations/instances_val2017.json") as src, open(ann, "wb") as dst:
                dst.write(src.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coco", action="store_true", help="also download COCO val2017 (~1.3 GB)")
    args = p.parse_args()

    for ref, folder in KAGGLE.items():
        kaggle_download(ref, RAW / folder)
    if args.coco:
        coco_download()
    print("downloads ready")


if __name__ == "__main__":
    main()
