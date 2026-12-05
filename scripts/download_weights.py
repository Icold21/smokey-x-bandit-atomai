"""Download Fruit Lens fine-tune weights from Hugging Face.

Usage:
    python scripts/download_weights.py
    python scripts/download_weights.py --repo Icold/fruit-lens-rfdetr-m
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "Icold/fruit-lens-rfdetr-m"

# Repository file -> local destination directory.
FILES = {
    "checkpoint_best_total.pth": ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-v2",
    "checkpoint_best_ema.pth": ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-v2",
    "last_ema.pth": ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-v2",
    "pearfix_emb.joblib": ROOT / "app" / "assets",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO,
                        help="Hugging Face model repository")
    parser.add_argument("--only", nargs="*", choices=sorted(FILES),
                        help="Download only these files")
    parser.add_argument("--token", default=None,
                        help="Optional Hugging Face token (public repo does not need one)")
    args = parser.parse_args()

    names = args.only or list(FILES)
    for name in names:
        target_dir = FILES[name]
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"downloading {args.repo}/{name} -> {target_dir}", flush=True)
        path = hf_hub_download(
            repo_id=args.repo,
            filename=name,
            local_dir=str(target_dir),
            token=args.token,
        )
        size = Path(path).stat().st_size
        print(f"  ok  {path} ({size / 1024 / 1024:.1f} MB)", flush=True)

    print(f"\nweights ready from https://huggingface.co/{args.repo}")
    print("Use the fine-tune with:")
    print('  PowerShell: $env:FRUIT_MODEL="rfdetr-m-ft"; .\\FruitLens.bat')
    print('  bash:       FRUIT_MODEL=rfdetr-m-ft python -m app')


if __name__ == "__main__":
    main()
