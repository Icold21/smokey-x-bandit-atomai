param(
    [string]$Venv = ".venv"
)

$Root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $Root "$Venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Error "Fruit Lens is not installed. Run scripts\install_windows.ps1 first."
    exit 1
}

Set-Location $Root
& $py -m app
exit $LASTEXITCODE
