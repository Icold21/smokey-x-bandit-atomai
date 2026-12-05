<#
.SYNOPSIS
    Build the Fruit Lens Windows installer.

.DESCRIPTION
    Default: compile the Inno Setup bootstrapper (installer/FruitLens.iss) into
    dist\FruitLens-Setup.exe. The bootstrapper copies the source and checkpoint,
    then optionally installs Python dependencies on the target machine.

    -Portable: first build the experimental, fully bundled PyInstaller app.
#>
[CmdletBinding()]
param(
    [string]$Venv = ".venv",
    [switch]$Portable,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($Portable) {
    $Vpy = Join-Path $Root "$Venv\Scripts\python.exe"
    if (-not (Test-Path $Vpy)) {
        throw "Run scripts\install_windows.ps1 first (or pass a valid -Venv)."
    }
    if (-not $SkipBuild) {
        Write-Host "`n==> Installing PyInstaller" -ForegroundColor Cyan
        & $Vpy -m pip install --upgrade pyinstaller
        if ($LASTEXITCODE -ne 0) { throw "Could not install PyInstaller." }

        Write-Host "`n==> Building portable app (several GB)" -ForegroundColor Cyan
        & $Vpy -m PyInstaller packaging\FruitLens.spec --noconfirm --clean
        if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
    }
    $portable = Join-Path $Root "dist\FruitLens\FruitLens.exe"
    if (-not (Test-Path $portable)) {
        throw "Portable build is missing: $portable"
    }
    Write-Host "`nPortable build: $(Join-Path $Root 'dist\FruitLens')" -ForegroundColor Green
    return
}

Write-Host "`n==> Building bootstrapper with Inno Setup" -ForegroundColor Cyan
$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if (-not $iscc) {
    $candidate = Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"
    if (Test-Path $candidate) {
        $iscc = Get-Item $candidate
    }
}
if (-not $iscc) {
    throw "Inno Setup not found. Install it with: winget install JRSoftware.InnoSetup"
}

& $iscc.Source "installer\FruitLens.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }

$setup = Join-Path $Root "dist\FruitLens-Setup.exe"
if (-not (Test-Path $setup)) { throw "Installer was not created: $setup" }
Write-Host "`nInstaller: $setup" -ForegroundColor Green
