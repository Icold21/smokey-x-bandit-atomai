<#
.SYNOPSIS
    Build the portable Fruit Lens app and, optionally, the Inno Setup installer.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -MakeSetup
#>
[CmdletBinding()]
param(
    [string]$Venv = ".venv",
    [switch]$SkipBuild,
    [switch]$MakeSetup
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Vpy = Join-Path $Root "$Venv\Scripts\python.exe"
if (-not (Test-Path $Vpy)) {
    throw "Run scripts\install_windows.ps1 first."
}

$dist = Join-Path $Root "dist\FruitLens"
if (-not $SkipBuild) {
    Write-Host "`n==> Installing PyInstaller" -ForegroundColor Cyan
    & $Vpy -m pip install --upgrade pyinstaller
    if ($LASTEXITCODE -ne 0) { throw "Could not install PyInstaller." }

    Write-Host "`n==> Building portable app" -ForegroundColor Cyan
    & $Vpy -m PyInstaller packaging\FruitLens.spec --noconfirm --clean
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
}

if (-not (Test-Path (Join-Path $dist "FruitLens.exe"))) {
    throw "Build is missing: $dist\FruitLens.exe"
}
Write-Host "`nPortable build: $dist" -ForegroundColor Green

if ($MakeSetup) {
    Write-Host "`n==> Building Inno Setup installer" -ForegroundColor Cyan
    $iscc = Get-Command iscc -ErrorAction SilentlyContinue
    if (-not $iscc) {
        throw "Inno Setup not found. Install it from https://jrsoftware.org/isinfo.php and run again."
    }
    & $iscc.Source "installer\FruitLens.iss"
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
    Write-Host "`nInstaller: $(Join-Path $Root 'dist\FruitLens-Setup.exe')" -ForegroundColor Green
} else {
    Write-Host "Add -MakeSetup to build dist\FruitLens-Setup.exe (requires Inno Setup 6)."
}
