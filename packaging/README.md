# Build the Windows installer

The released `dist/FruitLens-Setup.exe` is a **bootstrapper** built with Inno
Setup. It contains the source, recipe books, thresholds and the shipping `v2`
checkpoint (~119 MB), then runs the local setup on the target machine to create
`.venv` and install PyTorch/PyQt. Dependencies are not bundled because a CUDA
PyTorch build is several GB.

## Build the bootstrapper (recommended)

Install [Inno Setup 6](https://jrsoftware.org/isinfo.php):

```powershell
winget install JRSoftware.InnoSetup
```

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1
# dist\FruitLens-Setup.exe
```

The installer:

- installs per-user to `%LOCALAPPDATA%\Programs\FruitLens`, no admin rights;
- copies `app/`, `leaderboard/`, `scripts/`, recipe JSON, threshold JSON and
  `runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth`;
- optionally runs `scripts\install_windows.ps1` after installation;
- creates Start Menu and optional desktop shortcuts.

The target machine needs Python 3.10–3.12. User data (SQLite history, cached
cards, PDF imports, embeddings) goes to `%LOCALAPPDATA%\FruitLens`, not into the
installation directory.

## Experimental: fully bundled PyInstaller build

`packaging/FruitLens.spec` builds a one-folder app with PyTorch, transformers,
RF-DETR and the recipe books inside. This is large (several GB), needs about
10 GB free and is not the release path:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -Portable
# dist\FruitLens\FruitLens.exe
```

The spec bundles the fine-tune checkpoint only if
`runs/rfdetr/fruit-rfdetr-m-v2/checkpoint_best_total.pth` exists. RF-DETR-S
weights still download on first detection; Ollama is external.

## Release

Attach `dist/FruitLens-Setup.exe` to a GitHub Release. Do not commit the binary;
`dist/` and `build/` are gitignored.
