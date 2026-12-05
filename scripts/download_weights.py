"""Download Fruit Lens fine-tune weights from Hugging Face.

Usage:
    python scripts/download_weights.py                 # shipping v2 checkpoint
    python scripts/download_weights.py --variant bal2  # balanced 2-epoch run
    python scripts/download_weights.py --variant all   # every published checkpoint
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "Icold/fruit-lens-rfdetr-m"

# Repository prefix -> local destination directory.
VARIANTS = {
    "v2": {
        "prefix": "",
        "dest": ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-v2",
        "files": ("checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                  "last_ema.pth"),
    },
    "bal2": {
        "prefix": "bal2/",
        "dest": ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-bal2",
        "files": ("checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                  "last_ema.pth"),
    },
}
SHARED = {
    "pearfix_emb.joblib": ROOT / "app" / "assets",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO,
                        help="Hugging Face model repository")
    parser.add_argument("--variant", choices=["v2", "bal2", "all"], default="v2",
                        help="checkpoint variant to download")
    parser.add_argument("--only", nargs="*", choices=sorted(SHARED),
                        help="download only these shared files")
    parser.add_argument("--token", default=None,
                        help="optional Hugging Face token (public repo)")
    args = parser.parse_args()

    names = args.variant if args.variant != "all" else list(VARIANTS)
    names = [names] if isinstance(names, str) else names

    if args.only:
        jobs = [(name, SHARED[name]) for name in args.only]
    else:
        jobs = [("pearfix_emb.joblib", SHARED["pearfix_emb.joblib"])]
        for variant in names:
            spec = VARIANTS[variant]
            jobs += [(spec["prefix"] + name, spec["dest"])
                     for name in spec["files"]]

    for remote, target_dir in jobs:
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"downloading {args.repo}/{remote} -> {target_dir}", flush=True)
        path = hf_hub_download(
            repo_id=args.repo,
            filename=remote,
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
