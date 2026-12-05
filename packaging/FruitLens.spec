# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder build for Fruit Lens.

The build bundles the app code, recipe books, pearfix asset and threshold JSON.
Model weights stay out of git; RF-DETR-S downloads its COCO weights on first
use, and the optional fine-tune checkpoint is bundled only if it exists locally.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent

datas = []
binaries = []
hiddenimports = [
    "leaderboard.models",
    "leaderboard.evaluate",
    "leaderboard.pear_classifier",
    "app.recipes",
    "app.pdf_recipes",
    "app.llm",
    "app.pipeline",
    "app.db",
]

for folder, target in (
    (ROOT / "app" / "assets", "app/assets"),
    (ROOT / "data" / "recipes", "data/recipes"),
):
    if folder.exists():
        datas.append((str(folder), target))

for path in sorted((ROOT / "results").glob("*.json")):
    if "preds" not in path.name:
        datas.append((str(path), "results"))

checkpoint = (ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-v2"
              / "checkpoint_best_total.pth")
if checkpoint.exists():
    datas.append((str(checkpoint), "runs/rfdetr/fruit-rfdetr-m-v2"))

for package in (
    "torch", "torchvision", "transformers", "tokenizers", "safetensors",
    "sklearn", "scipy", "joblib", "peaceofcake", "ultralytics",
    "pycocotools", "timm", "PIL", "pandas", "numpy",
):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    except Exception:
        continue
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

a = Analysis(
    [str(ROOT / "packaging" / "entrypoint.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "jupyter", "notebook", "IPython", "kaggle"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FruitLens",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="FruitLens",
)
