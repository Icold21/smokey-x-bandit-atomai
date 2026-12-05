"""PyInstaller entry point for the packaged desktop app."""
import os
import sys
from pathlib import Path

# If the installer bundled the fine-tune, use it without extra environment
# setup. A user-provided FRUIT_MODEL always wins.
base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
checkpoint = (base / "runs" / "rfdetr" / "fruit-rfdetr-m-v2"
              / "checkpoint_best_total.pth")
if not os.environ.get("FRUIT_MODEL") and checkpoint.exists():
    os.environ["FRUIT_MODEL"] = "rfdetr-m-ft"

from app.ui import main  # noqa: E402

if __name__ == "__main__":
    main()
