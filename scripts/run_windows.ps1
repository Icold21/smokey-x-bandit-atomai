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
if (-not $env:FRUIT_MODEL -and
    (Test-Path (Join-Path $Root "runs\rfdetr\fruit-rfdetr-m-v2\checkpoint_best_total.pth"))) {
    $env:FRUIT_MODEL = "rfdetr-m-ft"
}
& $py -m app
exit $LASTEXITCODE
