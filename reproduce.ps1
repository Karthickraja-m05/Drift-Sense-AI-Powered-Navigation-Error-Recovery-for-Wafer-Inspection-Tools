# =========================================================================
# reproduce.ps1 -- PS2 Drift-Sense Automated Reproduction Script (PowerShell)
# =========================================================================
$ErrorActionPreference = "Stop"

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "                 PS2 DRIFT-SENSE REPRODUCIBILITY SUITE" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/3] Running 30-Second Live Demonstration (3 Scenarios)..." -ForegroundColor Yellow
python demo/run_demo.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "Demo execution failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "[2/3] Running Oracle Error Budget Decomposition (E0 to E3)..." -ForegroundColor Yellow
python code/error_budget.py --data v2/val --limit 20
if ($LASTEXITCODE -ne 0) {
    Write-Error "Error budget evaluation failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "[3/3] Running Standalone Single-Pair Inference Test..." -ForegroundColor Yellow
python infer.py --ref demo/reference.png --search demo/search.png --json
if ($LASTEXITCODE -ne 0) {
    Write-Error "Inference test failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "[SUCCESS] All Drift-Sense reproduction checks passed successfully!" -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
