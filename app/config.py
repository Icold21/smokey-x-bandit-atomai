"""Product configuration for the local fruit pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "app"
DB_PATH = Path(os.environ.get("FRUIT_DB", DATA / "history.sqlite"))
CACHE_PATH = DATA / "cards.json"

# rfdetr-s + pearfix is the best commercial compromise on the frozen holdout:
# 0.501 mAP50_4 / 0.541 macro F1_4, ~71 ms per image. rfdetr-m is slightly more
# accurate and slower; switch with FRUIT_MODEL=rfdetr-m.
MODEL_KEY = os.environ.get("FRUIT_MODEL", "rfdetr-s")
PEARFIX = os.environ.get("FRUIT_PEARFIX", "1") not in {"0", "false", "False"}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")

CLASSES = ["apple", "banana", "orange", "pear"]
CLASS_RU = {"apple": "яблоко", "banana": "банан", "orange": "апельсин", "pear": "груша"}
COLORS = {"apple": "#e63946", "banana": "#f4a261", "orange": "#f77f00", "pear": "#2a9d8f"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
