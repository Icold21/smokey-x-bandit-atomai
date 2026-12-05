<#
.SYNOPSIS
    One-command local installer for the Fruit Lens desktop app (Windows).

.DESCRIPTION
    Creates .venv, installs a CUDA or CPU PyTorch build, installs the runtime
    requirements, checks Ollama, and creates a desktop shortcut. Detection is
    fully local and works without Ollama; the KBJU card and recipe RAG need it.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Cpu
#>
[CmdletBinding()]
param(
    [string]$Python = "python",
    [string]$Venv = ".venv",
    [switch]$Cpu,
    [switch]$PullOllamaModel,
    [switch]$DownloadWeights,
    [switch]$NoShortcut
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Write-Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Write-Ok($text) { Write-Host "  OK  $text" -ForegroundColor Green }
function Write-Warn($text) { Write-Host "  !!  $text" -ForegroundColor Yellow }

Write-Step "Checking Python"
$version = & $Python -c "import sys; print('.'.join(map(str, sys.version_info[:3])))" 2>$null
if ($LASTEXITCODE -ne 0 -or -not $version) {
    throw "Python not found. Install Python 3.11 from https://www.python.org/downloads/ and enable 'Add python.exe to PATH'."
}
$parts = $version.Split('.')
$major = [int]$parts[0]
$minor = [int]$parts[1]
if ($major -ne 3 -or $minor -lt 10 -or $minor -gt 12) {
    throw "Python $version found. Use Python 3.10, 3.11 or 3.12 (3.11 recommended)."
}
Write-Ok "Python $version"

$VenvPath = Join-Path $Root $Venv
$Vpy = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path $Vpy)) {
    Write-Step "Creating virtual environment in $Venv"
    & $Python -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
} else {
    Write-Ok "Using existing virtual environment: $Venv"
}

Write-Step "Updating packaging tools"
& $Vpy -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed." }

Write-Step "Installing PyTorch"
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $Cpu -and $nvidia) {
    Write-Host "  NVIDIA GPU detected; installing the CUDA 12.4 build."
    & $Vpy -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
} else {
    if (-not $Cpu) { Write-Warn "nvidia-smi not found; installing the CPU build." }
    & $Vpy -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
}
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
Write-Ok "PyTorch installed"

Write-Step "Installing app requirements"
& $Vpy -m pip install -r (Join-Path $Root "requirements-app.txt")
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
Write-Ok "Dependencies installed"

Write-Step "Verifying imports"
& $Vpy -c "import PyQt6, torch, torchvision, transformers, sklearn, pypdf; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Import check failed; see the pip output above." }

if ($DownloadWeights) {
    Write-Step "Downloading fine-tune weights from Hugging Face"
    & $Vpy (Join-Path $Root "scripts\download_weights.py")
    if ($LASTEXITCODE -ne 0) { throw "Weight download failed." }
} else {
    Write-Host "`nFine-tune weights are optional. Download them later with:"
    Write-Host "  .\scripts\download_weights.ps1" -ForegroundColor White
    Write-Host "  https://huggingface.co/Icold/fruit-lens-rfdetr-m" -ForegroundColor White
}

Write-Step "Checking Ollama (optional)"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
$running = $false
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
    $running = $true
} catch { }
if (-not $ollama) {
    Write-Warn "Ollama not found. Detection works without it; KBJU and recipes do not."
    Write-Warn "Install it later from https://ollama.com/download"
} elseif (-not $running) {
    Write-Warn "Ollama is installed but not running. Start it with: ollama serve"
} else {
    Write-Ok "Ollama is running"
    if ($PullOllamaModel) {
        Write-Host "  Pulling qwen3.5:4b (about 2.5 GB)..."
        & ollama pull qwen3.5:4b
    } else {
        Write-Host "  Pull the model once with: ollama pull qwen3.5:4b"
    }
}

if (-not $NoShortcut) {
    Write-Step "Creating desktop shortcut"
    $desktop = [Environment]::GetFolderPath("Desktop")
    $shell = New-Object -ComObject WScript.Shell
    $lnk = $shell.CreateShortcut((Join-Path $desktop "Fruit Lens.lnk"))
    $lnk.TargetPath = Join-Path $Root "FruitLens.bat"
    $lnk.WorkingDirectory = $Root
    $lnk.Description = "Fruit Lens - local fruit detector and recipe app"
    $lnk.Save()
    Write-Ok "Shortcut created on the desktop"
}

Write-Host "`nFruit Lens is installed." -ForegroundColor Green
Write-Host "Start it with:"
Write-Host "  .\FruitLens.bat" -ForegroundColor White
Write-Host "or from PowerShell:"
Write-Host "  .\scripts\run_windows.ps1" -ForegroundColor White
Write-Host "`nOptional: use the four-class fine-tune if its checkpoint is present:"
Write-Host '  $env:FRUIT_MODEL="rfdetr-m-ft"; .\FruitLens.bat' -ForegroundColor White
Write-Host "Weights: https://huggingface.co/Icold/fruit-lens-rfdetr-m" -ForegroundColor White
