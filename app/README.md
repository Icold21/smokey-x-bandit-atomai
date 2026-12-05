# Fruit detector app

Local PyQt6 desktop app: open one photo, see boxes and per-class counts, save the
scene to SQLite, run batch folders/CSV, and build an optional KBJU card with a
local Ollama model. Detection never calls an external service.

## Install and run

```bash
pip install -r requirements.txt
python -m app
# or
python app/main.py
```

The first detection loads the RF-DETR weights (and the pear classifier with the
default model), so it can take a few seconds. Later images are fast: about 61 ms
for the fine-tune and 70–90 ms for the default pipeline on the 6 GB GPU.

Optional local LLM card:

```bash
ollama pull qwen3.5:4b       # already present on the hackathon machine
ollama serve                 # usually started by the desktop app
```

## What is inside

| File | Role |
| --- | --- |
| `app/pipeline.py` | detector adapter, NMS, pear re-labelling, batch CSV, thumbnails |
| `app/db.py` | SQLite scenes and cached KBJU cards |
| `app/llm.py` | Ollama client (`qwen3.5:4b`, JSON output) |
| `app/ui.py` | PyQt6 window: detection tab and history tab |
| `app/config.py` | model choice, thresholds, colours, paths |

### Model

The zero-setup default is **RF-DETR-S + pearfix-emb** (Apache 2.0):

- confidence threshold from `results/rfdetr-s.json`;
- pear threshold from `results/rfdetr-s+pearfix-emb.json`;
- apple/pear boxes re-labelled by the frozen-embedding crop classifier.

The strongest option, and the model the benchmark treats as the shipping target,
is the four-class fine-tune:

```bash
# checkpoint lives under runs/rfdetr/fruit-rfdetr-m-v2/
FRUIT_MODEL=rfdetr-m-ft python -m app        # PowerShell: $env:FRUIT_MODEL="rfdetr-m-ft"
```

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

### Batch

- **Folder**: every image below the folder, recursively.
- **CSV**: first column is an image path; relative paths are resolved against the
  CSV directory.

Output goes to `fruit_results/detections.csv` (one row per object) and
`fruit_results/detections_summary.csv` (one row per image). Batch mode never calls
the LLM.

### History

The second tab lists saved scenes, shows the image with boxes, exports the whole
history to CSV/JSON, deletes a scene, and can build the KBJU card for a saved
scene. Exported CSV uses `;` and UTF-8 BOM so Excel opens it correctly.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `FRUIT_MODEL` | `rfdetr-s` | detector key from `leaderboard/models.py` |
| `FRUIT_PEARFIX` | `1` (`0` for `-ft` models) | re-label apple/pear with the crop classifier |
| `FRUIT_DB` | `data/app/history.sqlite` | history database path |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen3.5:4b` | local model for the KBJU card |

## Privacy and limits

- Detection and the KBJU card run on the local machine. No image, box or text is
  sent to a closed detector API.
- The KBJU values are approximate and model-generated; the card says so. Do not
  treat them as medical or dietary advice.
- The app shows what the detector sees. A scene is “empty” when no target box is
  above the tuned confidence threshold.
- The pear classifier only re-labels existing apple/pear boxes; it cannot add a
  box for a missed pear.

## Tests

```bash
python -m pytest tests/test_app.py -q
```

The UI shell is tested with `QT_QPA_PLATFORM=offscreen`; the detector is replaced
by a fake in pipeline tests, so the suite does not need a GPU.
