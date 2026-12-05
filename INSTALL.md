# Install Fruit Lens

Fruit Lens runs locally. Detection needs Python and PyTorch; the KBJU card and
the LLM recipe steps additionally need [Ollama](https://ollama.com/download)
with `qwen3.5:4b`. Without Ollama the detector, history, batch mode and
deterministic recipe retrieval still work.

## Requirements

- Windows 10/11 (tested), Linux or macOS;
- Python **3.10–3.12** (3.11 recommended);
- 8 GB RAM minimum; an NVIDIA GPU is optional;
- ~5 GB disk for Python packages, plus model weights on first use;
- Ollama only for the KBJU card and the LLM query/rerank steps.

## Prebuilt installer (Windows)

Download **`FruitLens-Setup.exe`** (about 119 MB) from the
[GitHub Releases](https://github.com/Icold21/smokey-x-bandit-atomai/releases)
page and run it. The installer:

1. copies the app, recipe books, thresholds and the `v2` checkpoint to
   `%LOCALAPPDATA%\Programs\FruitLens`;
2. optionally runs the local setup to create `.venv` and install PyTorch/PyQt
   (several GB, downloaded on first install);
3. creates Start Menu and optional desktop shortcuts.

It needs **Python 3.10–3.12** on the target machine. Dependencies are not
bundled because a CUDA PyTorch build is several GB; the installer downloads the
right CUDA or CPU build automatically. The installer is per-user and does not
require administrator rights.

If Python is missing, install it first from
[python.org](https://www.python.org/downloads/) with “Add python.exe to PATH”.

## Quick install from source (Windows)

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
```

The script:

1. checks Python;
2. creates `.venv`;
3. installs CUDA 12.4 PyTorch if `nvidia-smi` is present, otherwise CPU PyTorch;
4. installs `requirements-app.txt`;
5. verifies the imports;
6. checks whether Ollama is installed and running;
7. creates a **Fruit Lens** shortcut on the desktop.

Start the app by double-clicking `FruitLens.bat` or the desktop shortcut.

Useful options:

```powershell
# Force the CPU build
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Cpu

# Also pull the Ollama model (about 2.5 GB)
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -PullOllamaModel

# Also download the fine-tune checkpoints from Hugging Face
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -DownloadWeights

# No desktop shortcut
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -NoShortcut
```

## Manual install (any OS)

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# Optional but recommended on NVIDIA: install the CUDA build first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements-app.txt

# optional accuracy upgrade: four-class fine-tune from Hugging Face
python scripts/download_weights.py

python -m app
```

For development and benchmarks use `requirements.txt` instead; fine-tuning
adds `requirements-train.txt`. See [README.md](README.md).

## Ollama (optional)

```bash
ollama pull qwen3.5:4b
ollama serve
```

The app uses `http://127.0.0.1:11434` by default. Change the URL and model in
the **Рецепты** tab, or with `OLLAMA_URL` / `OLLAMA_MODEL`.

## Weights (Hugging Face)

The fine-tune checkpoints are published on Hugging Face:

**https://huggingface.co/Icold/fruit-lens-rfdetr-m**

Download them into the expected local paths with one command:

```powershell
# Windows
.\scripts\download_weights.ps1
# or: .venv\Scripts\python.exe scripts\download_weights.py

# Linux/macOS
python scripts/download_weights.py
```

The script downloads:

| File | Local path | Size |
| --- | --- | --- |
| `checkpoint_best_total.pth` | `runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth` | ~127 MB |
| `checkpoint_best_ema.pth` | `runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_ema.pth` | ~127 MB |
| `last_ema.pth` | `runs/rfdetr/fruit-rfdetr-m-v2/last_ema.pth` | ~127 MB |
| `pearfix_emb.joblib` | `app/assets/pearfix_emb.joblib` | 15 KB |

The repository also has the class-balanced 2-epoch run under `bal2/`
(`bal2/checkpoint_best_total.pth`, etc.). Download it with
`python scripts/download_weights.py --variant bal2`; `--variant all` fetches
both runs. The default download remains the shipping `v2` checkpoint.

Direct links:

- [checkpoint_best_total.pth](https://huggingface.co/Icold/fruit-lens-rfdetr-m/resolve/main/checkpoint_best_total.pth)
- [checkpoint_best_ema.pth](https://huggingface.co/Icold/fruit-lens-rfdetr-m/resolve/main/checkpoint_best_ema.pth)
- [last_ema.pth](https://huggingface.co/Icold/fruit-lens-rfdetr-m/resolve/main/last_ema.pth)
- [pearfix_emb.joblib](https://huggingface.co/Icold/fruit-lens-rfdetr-m/resolve/main/pearfix_emb.joblib)

After downloading, `FruitLens.bat` and `scripts/run_windows.ps1` detect the
checkpoint automatically. To force it explicitly:

```powershell
$env:FRUIT_MODEL="rfdetr-m-ft"
.\FruitLens.bat
```

Other model assets are downloaded from their public sources:

- **Default detector:** RF-DETR-S COCO weights download automatically on first
  detection and are cached by `peaceofcake` in `~/.cache/roboflow/models`.
- **Recipe embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  downloads on the first search and is cached in `~/.cache/huggingface`.
- Without the embedding checkpoint, recipe retrieval falls back to TF-IDF and
  fruit keywords.

Rebuilding the fine-tune is optional; the command is in
[README.md](README.md#model-and-training).

## Rebuilding the installer

The released `FruitLens-Setup.exe` is a small bootstrapper built with Inno Setup.
It contains the source, recipe books, thresholds and the `v2` checkpoint, then
runs `scripts\install_windows.ps1` on the target machine to install PyTorch and
the rest. This keeps the installer at ~119 MB instead of several GB.

```powershell
# Requires Inno Setup 6 (winget install JRSoftware.InnoSetup)
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1
# dist\FruitLens-Setup.exe
```

An experimental fully bundled PyInstaller build is also available:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -Portable
# dist\FruitLens\FruitLens.exe (large; needs ~10 GB free)
```

Details: [packaging/README.md](packaging/README.md). The installer is per-user
and writes history/imports to `%LOCALAPPDATA%\FruitLens`.

## First run

1. Open a photo or a folder.
2. Check the boxes and per-class counts.
3. Press **Карточка КБЖУ** for the optional nutrition card.
4. Press **Найти рецепт**, type a request and choose 1–20 results.
5. Import a PDF cookbook with **Загрузить PDF-книгу** if you want your own
   recipes in the local library.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `python` not found | Reinstall Python 3.11 and enable “Add python.exe to PATH”. |
| `torch.cuda.is_available()` is `False` | Reinstall PyTorch with the CUDA index URL; update the NVIDIA driver. |
| KBJU or recipes time out | Start Ollama (`ollama serve`) and pull `qwen3.5:4b`. |
| Recipe search works but has no LLM explanations | Ollama is down; deterministic retrieval is the fallback. |
| `No module named rfdetr` | Fine-tuning only: install `requirements-train.txt`. |
| App is slow on CPU | Use a GPU build or lower the image size; detection remains local. |
| Fine-tune checkpoint not found | Run `scripts/download_weights.py` or use the default `rfdetr-s` model. |
| Hugging Face download fails | Check the connection, then download the file manually from https://huggingface.co/Icold/fruit-lens-rfdetr-m into `runs/rfdetr/fruit-rfdetr-m-v2/`. |

## Uninstall

- Manual install: delete `.venv` and the repository folder.
- Inno Setup install: use Windows *Apps & features*.
- User data lives in `%LOCALAPPDATA%\FruitLens` (history, cache, PDF imports);
  delete it manually if you want a clean slate.
