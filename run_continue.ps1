$Python = ".\venv\Scripts\python.exe"
$ErrorActionPreference = "Continue"

Write-Host "=== CONTINUING PIPELINE WITH GPU OPTIMIZATION ===" -ForegroundColor Cyan
Write-Host "Most training runs are already complete. Skipping data splits and graph construction." -ForegroundColor Cyan

Write-Host "`n[1/6] Running Overall Baselines (will skip cached results)..." -ForegroundColor Yellow
& $Python -m src.experiments.run_overall

Write-Host "`n[2/6] Running Graph Ablation..." -ForegroundColor Yellow
& $Python -m src.experiments.run_ablation

Write-Host "`n[3/6] Running Leakage Analysis..." -ForegroundColor Yellow
& $Python -m src.experiments.run_leakage

Write-Host "`n[4/6] Running Sparse-Skill Evaluation..." -ForegroundColor Yellow
& $Python -m src.experiments.run_sparse_skill

Write-Host "`n[5/6] Running Sensitivity Analysis..." -ForegroundColor Yellow
& $Python -m src.experiments.run_sensitivity

Write-Host "`n[6/6] Generating Final LaTeX Tables..." -ForegroundColor Yellow
& $Python -m src.experiments.make_tables

Write-Host "`n=== PIPELINE COMPLETE ===" -ForegroundColor Green
Write-Host "Results:" -ForegroundColor White
Get-ChildItem results\tables\*.csv | Format-Table Name, Length, LastWriteTime -AutoSize
