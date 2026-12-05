# Rebuild every derived result after a detector run: slices, occluded view,
# tables, tests. Run after `leaderboard/run.py` (and optionally pearfix /
# boxverifier / fine-tune rows).
#
#   powershell -ExecutionPolicy Bypass -File train/rebuild_results.ps1
#
# Native Python output is appended with `cmd /c ... >>` so it stays UTF-8; the
# `*>>` PowerShell operator re-encodes native stderr as UTF-16 and corrupts the
# log. Python also needs UTF-8 or the Rich validation tables crash on cp1251.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$log = "results/rebuild_results.log"
function Log($m) {
    $line = "$(Get-Date -Format o) $m"
    Write-Output $line
    Add-Content -Path $log -Value $line -Encoding utf8
}
function Run($cmd) {
    cmd /c "$cmd >> $log 2>&1"
}

Log "ensembles"
Run "python leaderboard/ensembles.py"
Log "slices"
Run "python leaderboard/slices.py"
Log "holdout views"
Run "python datasets/build_views.py"
Run "python leaderboard/view_eval.py"
Log "occluded view"
Run "python leaderboard/occluded_eval.py"
Log "tables"
cmd /c "python leaderboard/tables.py > results/tables.md 2>> $log"
Log "pear analysis"
Run "python leaderboard/pear_analysis.py --models grounding-dino-t,rfdetr-s,rfdetr-m,rfdetr-m-ft"
Log "tests"
Run "python -m pytest tests -q"
Log "done"
