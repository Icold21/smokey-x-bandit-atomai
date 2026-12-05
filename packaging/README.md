# Build the Windows installer

The repository contains the build scripts, not the compiled binaries. Building
locally produces:

- `dist/FruitLens/FruitLens.exe` — portable one-folder app;
- `dist/FruitLens-Setup.exe` — optional Inno Setup installer.

Binary artefacts are intentionally not committed. Attach them to a GitHub
Release if needed.

## 1. Install the runtime first

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
```

## 2. Build the portable app

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1
```

This installs PyInstaller into `.venv`, collects PyTorch, transformers,
RF-DETR, the recipe books, thresholds and the pearfix asset, and writes the
one-folder build to `dist/FruitLens`.

The build is large (PyTorch plus transformers). Expect several GB and a few
minutes. The optional fine-tune checkpoint is bundled only when
`runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth` exists.

## 3. Build the setup executable (optional)

Install [Inno Setup 6](https://jrsoftware.org/isinfo.php), then run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -MakeSetup
```

or compile manually:

```powershell
iscc installer\FruitLens.iss
```

The installer is per-user (`%LOCALAPPDATA%\Programs\FruitLens`), so it does not
need administrator rights. User data (SQLite history, cached cards, imported
PDF recipes, embeddings) is written to `%LOCALAPPDATA%\FruitLens`, not into the
installation directory.

## Notes

- RF-DETR-S weights download on first detection; the fine-tune needs its
  checkpoint bundled or placed under `runs/rfdetr/`.
- Ollama and `qwen3.5:4b` are not bundled. Without them detection still works;
  the KBJU card and the LLM recipe steps are disabled, and recipe retrieval
  falls back to TF-IDF.
- PyInstaller cannot cross-compile: build the Windows installer on Windows.
