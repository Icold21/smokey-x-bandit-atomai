# Wait for the long Grounding DINO run, then finish the commercial leaderboard.
# Run in the background: powershell -ExecutionPolicy Bypass -File train/overnight_bench.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "results/overnight_bench.log"
function Log($m) {
    $line = "$(Get-Date -Format o) $m"
    Write-Output $line
    Add-Content -Path $log -Value $line
}
Log "watcher started; waiting for grounding-dino-t.json"
$deadline = (Get-Date).AddHours(2)
while (-not (Test-Path "results/grounding-dino-t.json")) {
    if ((Get-Date) -gt $deadline) { Log "timeout waiting for grounding"; exit 1 }
    Start-Sleep -Seconds 30
}
Log "grounding finished; pearfix"
python leaderboard/pear_classifier.py postprocess --model grounding-dino-t --kind emb *>> $log
Log "ensembles"
python leaderboard/ensembles.py *>> $log
python leaderboard/ensemble_tune.py *>> $log
Log "slices"
python leaderboard/slices.py *>> $log
Log "occluded view"
python leaderboard/occluded_eval.py *>> $log
Log "tables"
python leaderboard/tables.py > results/tables.md 2>> $log
Log "pear analysis"
python leaderboard/pear_analysis.py --models grounding-dino-t,rfdetr-s,rfdetr-m *>> $log
Log "tests"
python -m pytest tests -q *>> $log
Log "done"
