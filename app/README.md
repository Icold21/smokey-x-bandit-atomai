# Fruit Lens app

Local PyQt6 desktop app: open one photo, see boxes and per-class counts, save the
scene to SQLite, run batch folders/CSV, build an optional KBJU card, and run a
local recipe RAG over the detected fruit. Detection and recipes never call an
external service.

## Install and run

End users: see [INSTALL.md](../INSTALL.md), [USAGE.md](../USAGE.md) or run
`scripts\install_windows.ps1`. The commands below are the manual path.

```bash
pip install -r requirements.txt
python -m app
# or
python app/main.py
```

The first detection loads the RF-DETR weights (and the pear classifier with the
default model), so it can take a few seconds. Later images are fast: about 61 ms
for the fine-tune and 70–90 ms for the default pipeline on the 6 GB GPU.

The same single-image recipe path is available from the CLI:

```bash
python -m app.cli recipe photo.jpg --query "быстрый завтрак" --top 5
python -m app.cli recipe photo.jpg --query "что-то с грушей" --top 3 --json
```

Optional local LLM card and recipe search:

```bash
ollama pull qwen3.5:4b       # already present on the hackathon machine
ollama serve                 # usually started by the desktop app
```

The recipe index uses a local multilingual sentence-embedding model. It is
downloaded from HuggingFace on first search and cached on disk; after that the
whole recipe path works offline. If the model cannot be loaded, the app silently
falls back to TF-IDF + fruit-keyword retrieval.

## What is inside

| File | Role |
| --- | --- |
| `app/pipeline.py` | detector adapter, NMS, pear re-labelling, batch CSV, thumbnails |
| `app/db.py` | SQLite scenes and cached KBJU cards |
| `app/llm.py` | Ollama client for the KBJU card (`qwen3.5:4b`, JSON output) |
| `app/recipes.py` | recipe store, hybrid retrieval, Ollama query generation/rerank |
| `app/ui.py` | PyQt6 window: detection, recipes and history tabs |
| `app/config.py` | model choice, thresholds, colours, paths, RAG settings |
| `data/recipes/recipes.json` | curated local fruit recipe book (33 cards) |
| `data/recipes/recipes_public_domain.json` | 576 historical public-domain fruit recipes with provenance |
| `app/pdf_recipes.py` | PDF cookbook parser; imports into the user JSON store |

### Model

If the fine-tune checkpoint is present (the installer ships it), the app selects
**rfdetr-m-ft** automatically. Without it, the zero-setup fallback is
**RF-DETR-S + pearfix-emb** (Apache 2.0):

- confidence threshold from `results/rfdetr-s.json`;
- pear threshold from `results/rfdetr-s+pearfix-emb.json`;
- apple/pear boxes re-labelled by the frozen-embedding crop classifier.

The strongest option, and the model the benchmark treats as the shipping target,
is the four-class fine-tune:

```bash
# checkpoint lives under runs/rfdetr/fruit-rfdetr-m-v2/
python scripts/download_weights.py           # from https://huggingface.co/Icold/fruit-lens-rfdetr-m
FRUIT_MODEL=rfdetr-m-ft python -m app        # PowerShell: $env:FRUIT_MODEL="rfdetr-m-ft"
```

`FruitLens.bat`, `scripts/run_windows.ps1` and the packaged app auto-select the
fine-tune when the downloaded checkpoint exists. The class-balanced variant is
selectable with `FRUIT_MODEL=rfdetr-m-bal2`; it is stronger on hard/crowded
scenes but has more empty-scene false positives.

It scores 0.675 mAP50_4 / 0.645 macro F1_4 and already has a pear head, so
`pearfix` is disabled automatically for `-ft` models. Set `FRUIT_PEARFIX=0`
explicitly for the other detectors to skip the post-process. The default
`rfdetr-s` + pearfix path needs no local training run. YOLO models are not
shipped because their AGPL/GPL licence is incompatible with a closed product.

If the result files are missing, the app falls back to `conf=0.40` and
`pear_threshold=0.65`; the numbers are then uncalibrated.

### Single image

1. Open a photo.
2. Boxes are drawn with class and confidence; the table lists coordinates.
3. The counters show apple / banana / orange / pear.
4. **Save scene** writes image path, timestamp, model, thresholds, counts,
   detections and a 640 px thumbnail to SQLite.
5. **KBJU card** asks the local model for per-100 g values and one serving idea.
6. **Найти рецепт** jumps to the recipe tab with the current counts.

### Recipes (local RAG)

The **Recipes** tab uses the counts from the current single-image detection. It is
not part of batch mode.

1. Choose the Ollama URL and model (`Обновить модели` fills the list from
   `/api/tags`).
2. Enter a free-form request, for example “быстрый завтрак без духовки”.
3. Choose how many recipes to return (1–20).
4. **Найти рецепт** runs the local RAG pipeline:
   - Ollama generates 3–5 search queries from the detected fruit and the request;
   - a regex/stem prefilter keeps recipes that mention the detected fruit;
   - hybrid TF-IDF + multilingual embedding retrieval returns the top candidates;
   - Ollama sees only those candidates and picks the best recipes, explaining why
     each one fits; fruit detected and passed to the prompt is ticked in the
     ingredient list locally.

The Recipes tab shows the path to the main JSON book in a read-only line.
The file is meant to be edited by hand; restart the app after changes. The
public-domain book sits next to it. PDF imports go to
`%LOCALAPPDATA%\FruitLens\user_recipes.json` in the installed build (source:
`data/recipes/user_recipes.json`).

The library is local JSON:

- `data/recipes/recipes.json` — 33 curated Russian cards;
- `data/recipes/recipes_public_domain.json` — 576 historical public-domain
  recipes from the Open Recipe Archive (apple/banana/orange/pear only), with
  source title, year and URL;
- `data/recipes/user_recipes.json` — your own PDF imports, gitignored.

The LLM never sees the whole library, only the retrieved top-k. If Ollama is down,
retrieval still returns the best keyword/hybrid matches with a deterministic
explanation. For historical English recipes the model is asked to translate the
selected card fields to Russian; if that fails, the original text is shown with
its source.

**Importing a PDF cookbook:** in the Recipes tab press **Загрузить PDF-книгу** and
choose a PDF. The parser looks for one recipe per page (title, ingredients,
directions), keeps pages that mention a target fruit, and adds them to the local
JSON store. The same is available from the CLI:

```bash
python -m app.cli import-recipes book.pdf
```

The parser is deliberately simple; illustrated or two-column PDFs may need
manual cleanup, and pages without a target fruit are skipped.

![Recipe tab](../docs/recipe_screenshot.png)

### Batch

- **Folder**: every image below the folder, recursively.
- **CSV**: first column is an image path; relative paths are resolved against the
  CSV directory.

Output goes to `fruit_results/detections.csv` (one row per object) and
`fruit_results/detections_summary.csv` (one row per image). Batch mode never calls
the LLM.

### History

The **History** tab lists saved scenes, shows the image with boxes, exports the
whole history to CSV/JSON, deletes a scene, and can build the KBJU card for a
saved scene. Exported CSV uses `;` and UTF-8 BOM so Excel opens it correctly.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `FRUIT_MODEL` | `rfdetr-s` | detector key from `leaderboard/models.py` |
| `FRUIT_PEARFIX` | `1` (`0` for `-ft` models) | re-label apple/pear with the crop classifier |
| `FRUIT_DB` | `data/app/history.sqlite` | history database path |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen3.5:4b` | local model for the KBJU card and recipe RAG |
| `FRUIT_RECIPES` | `data/recipes/recipes.json` | curated recipe book |
| `FRUIT_RECIPES_PUBLIC` | `data/recipes/recipes_public_domain.json` | public-domain historical corpus |
| `FRUIT_RECIPES_USER` | `data/recipes/user_recipes.json` | PDF imports (gitignored) |
| `FRUIT_RECIPE_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | local embedding checkpoint |
| `FRUIT_RECIPE_EMBEDDINGS` | `1` | set `0` to force the TF-IDF fallback |
| `FRUIT_RECIPE_TOP_K` | `5` | default number of recipes |

## Privacy and limits

- Detection, the KBJU card and recipe RAG run on the local machine. No image, box
  or text is sent to a closed detector API. Only public model weights are
  downloaded on first use; inference is local.
- The KBJU values are approximate and model-generated; the card says so. Do not
  treat them as medical or dietary advice.
- The app shows what the detector sees. A scene is “empty” when no target box is
  above the tuned confidence threshold.
- The pear classifier only re-labels existing apple/pear boxes; it cannot add a
  box for a missed pear.

## Tests

```bash
python -m pytest tests -q
# 30 passed in ~6 s
```

The UI shell is tested with `QT_QPA_PLATFORM=offscreen`; the detector is replaced
by a fake in pipeline tests, so the suite does not need a GPU. Recipe tests use
the TF-IDF path, a fake LLM and a generated PDF, so they do not need Ollama or
network model downloads.
