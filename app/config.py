"""Product configuration for the local fruit pipeline."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# PyInstaller puts bundled files under sys._MEIPASS (one-folder: _internal).
# Writable state must not live next to the executable in Program Files.
BUNDLE = Path(getattr(sys, "_MEIPASS", ROOT))
FROZEN = bool(getattr(sys, "frozen", False))
if FROZEN:
    DATA = Path(os.environ.get(
        "FRUIT_DATA",
        Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FruitLens"))
else:
    DATA = ROOT / "data" / "app"
DB_PATH = Path(os.environ.get("FRUIT_DB", DATA / "history.sqlite"))
CACHE_PATH = DATA / "cards.json"

# Default: rfdetr-s + pearfix, which needs no local training run. The four-class
# fine-tune is the strongest option once its checkpoint exists:
#   FRUIT_MODEL=rfdetr-m-ft python -m app
# It already has a pear head, so pearfix is off by default for it.
_FINE_TUNE = ROOT / "runs" / "rfdetr" / "fruit-rfdetr-m-v2" / "checkpoint_best_total.pth"
MODEL_KEY = os.environ.get("FRUIT_MODEL") or (
    "rfdetr-m-ft" if _FINE_TUNE.exists() else "rfdetr-s")
# Four-class fine-tunes already have a pear head; pearfix would overwrite it.
_FOUR_CLASS = {"rfdetr-m-ft", "rfdetr-m-bal2"}
_default_pearfix = "0" if (MODEL_KEY.endswith("-ft") or MODEL_KEY in _FOUR_CLASS) else "1"
PEARFIX = os.environ.get("FRUIT_PEARFIX", _default_pearfix) not in {"0", "false", "False"}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")

# Local recipe RAG. Embeddings are optional: TF-IDF and fruit-keyword coverage
# still work if sentence-transformers or its model cannot be loaded.
RECIPE_PATH = Path(os.environ.get(
    "FRUIT_RECIPES", BUNDLE / "data" / "recipes" / "recipes.json"))
RECIPE_PUBLIC_PATH = Path(os.environ.get(
    "FRUIT_RECIPES_PUBLIC", RECIPE_PATH.parent / "recipes_public_domain.json"))
RECIPE_USER_DEFAULT = (DATA / "user_recipes.json" if FROZEN
                       else RECIPE_PATH.parent / "user_recipes.json")
RECIPE_USER_PATH = Path(os.environ.get(
    "FRUIT_RECIPES_USER", RECIPE_USER_DEFAULT))
RECIPE_CACHE = DATA / "recipe_embeddings.npz"
RECIPE_EMBED_MODEL = os.environ.get(
    "FRUIT_RECIPE_EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
RECIPE_EMBEDDINGS = os.environ.get(
    "FRUIT_RECIPE_EMBEDDINGS", "1") not in {"0", "false", "False"}
RECIPE_TOP_K = int(os.environ.get("FRUIT_RECIPE_TOP_K", "5"))

CLASSES = ["apple", "banana", "orange", "pear"]
CLASS_RU = {"apple": "яблоко", "banana": "банан", "orange": "апельсин", "pear": "груша"}
COLORS = {"apple": "#e63946", "banana": "#f4a261", "orange": "#f77f00", "pear": "#2a9d8f"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
