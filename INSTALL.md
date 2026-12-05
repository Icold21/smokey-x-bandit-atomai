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

## Quick install (Windows)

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

## Models

- **Default:** RF-DETR-S COCO weights download automatically on first detection
  and are cached by `peaceofcake`.
- **Shipping fine-tune:** `runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth`
  (133 MB, gitignored). Rebuild it with the command in
  [README.md](README.md#model-and-training), then run:

```powershell
$env:FRUIT_MODEL="rfdetr-m-ft"
.\FruitLens.bat
```

- **Recipe embeddings:** the multilingual checkpoint downloads on the first
  search and is cached. If it cannot be downloaded, retrieval falls back to
  TF-IDF and fruit keywords.

## Installer executable

The repository ships the build scripts, not a compiled `.exe`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1
# dist\FruitLens\FruitLens.exe  (portable)

powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -MakeSetup
# dist\FruitLens-Setup.exe      (requires Inno Setup 6)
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
| Fine-tune checkpoint not found | Build it or use the default `rfdetr-s` model. |

## Uninstall

- Manual install: delete `.venv` and the repository folder.
- Inno Setup install: use Windows *Apps & features*.
- User data lives in `%LOCALAPPDATA%\FruitLens` (history, cache, PDF imports);
  delete it manually if you want a clean slate.
