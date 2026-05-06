###############################################################################
#  run_full_pipeline_multiseed.ps1
#  Full pipeline with per-seed 70/10/20 learner splits
#  Datasets: assist2012, junyi
#  Seeds   : 42, 43, 44
###############################################################################

param(
    [switch]$SkipSplits,
    [switch]$SkipGraphs,
    [switch]$SkipBaselines
)

$Python  = ".\venv\Scripts\python.exe"
$ErrorActionPreference = "Continue"
$Seeds   = @(42, 43, 44)
$Datasets= @("assist2012", "junyi")

function Log($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[$ts] $msg" -ForegroundColor Cyan
}
function LogOK($msg)   { Write-Host "  OK  : $msg" -ForegroundColor Green }
function LogWarn($msg) { Write-Host "  WARN: $msg" -ForegroundColor Yellow }

Log "=== FULL MULTI-SEED PIPELINE START (70/10/20) ==="

# ── STEP 1-2: Multi-seed splits ────────────────────────────
if (-not $SkipSplits) {
    Log "Step 1-2: Generating 70/10/20 splits for seeds 42, 43, 44"
    & $Python -m src.data.split_multiseed --seeds 42 43 44
    LogOK "All splits generated"
} else {
    LogWarn "Skipping split generation (--SkipSplits)"
}

# ── STEP 3: Build graphs for each seed split ───────────────
if (-not $SkipGraphs) {
    foreach ($ds in $Datasets) {
        $cfg = "configs/dataset_${ds}.yaml"
        foreach ($seed in $Seeds) {
            Log "Build graphs: $ds / seed=$seed"
            & $Python -m src.graph.leakage_graphs_seeded `
                --dataset_config $cfg `
                --graph_config   configs/graph_default.yaml `
                --seed           $seed
            LogOK "Graphs: $ds seed=$seed"
        }
    }
    Log "Graph statistics"
    & $Python -m src.graph.graph_stats
    LogOK "graph_statistics.csv saved"
} else {
    LogWarn "Skipping graph construction (--SkipGraphs)"
}

# ── STEP 4: Overall baselines ──────────────────────────────
if (-not $SkipBaselines) {
    Log "Step 4: Overall experiments (DKT + GKT, all seeds, both datasets)"
    & $Python -m src.experiments.run_overall
    LogOK "overall_performance.csv saved"
} else {
    LogWarn "Skipping baselines (--SkipBaselines)"
}

# ── STEP 5-8: Ablation, Leakage, Sparse, Tables ────────────
Log "Step 5: Relation ablation"
& $Python -m src.experiments.run_ablation
LogOK "relation_ablation.csv saved"

Log "Step 6: Leakage analysis"
& $Python -m src.experiments.run_leakage
LogOK "leakage_analysis.csv saved"

Log "Step 7: Sparse-skill evaluation"
& $Python -m src.experiments.run_sparse_skill
LogOK "sparse_skill_results.csv saved"

Log "Step 8: Generate LaTeX tables"
& $Python -m src.experiments.make_tables
LogOK "LaTeX tables saved"

Log "=== PIPELINE COMPLETE ==="
Write-Host ""
Write-Host "Results:" -ForegroundColor White
Get-ChildItem results\tables\*.csv | Format-Table Name, Length, LastWriteTime -AutoSize
