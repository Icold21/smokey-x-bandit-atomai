param(
    [string]$Repo = "Icold/fruit-lens-rfdetr-m",
    [string]$Venv = ".venv"
)

$Root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $Root "$Venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

Set-Location $Root
& $py scripts\download_weights.py --repo $Repo
exit $LASTEXITCODE
