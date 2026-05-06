###############################################################################
#  run_full_pipeline.ps1
#  Master script - runs the COMPLETE experiment pipeline end-to-end.
#
#  Datasets : assist2012, junyi
#  Models   : DKT, GKT
#  Seeds    : 42, 43, 44
#  Graphs   : no_graph, pre_only, co_only, full  (overall)
#             all 8 variants                      (ablation)
#  Scopes   : train_only (main), train_val, full_data (leakage analysis)
#
#  Usage:
#    .\run_full_pipeline.ps1
#    .\run_full_pipeline.ps1 -SkipPreprocess   # skip steps 1-2 if done
#    .\run_full_pipeline.ps1 -SkipGraphs       # skip step 3 if done
###############################################################################

param(
    [switch]$SkipPreprocess,
    [switch]$SkipGraphs,
    [switch]$SkipBaselines
)

$Python = ".\venv\Scripts\python.exe"
$ErrorActionPreference = "Continue"   # keep going on non-fatal errors

function Log($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[$ts] $msg" -ForegroundColor Cyan
}
function LogOK($msg) {
    Write-Host "  OK: $msg" -ForegroundColor Green
}
function LogWarn($msg) {
    Write-Host "  WARN: $msg" -ForegroundColor Yellow
}

Log "=== FULL EXPERIMENT PIPELINE START ==="

# ---------------------------------------------------------------------------
# STEP 1 & 2 : Preprocess + split + stats for both datasets
# ---------------------------------------------------------------------------
if (-not $SkipPreprocess) {
    foreach ($cfg in @("configs/dataset_assist2012.yaml", "configs/dataset_junyi.yaml")) {
        Log "Preprocess: $cfg"
        & $Python -m src.data.preprocess --config $cfg
        Log "Split: $cfg"
        & $Python -m src.data.split      --config $cfg
        Log "Skill stats: $cfg"
        & $Python -m src.data.skill_stats --config $cfg
        LogOK "$cfg done"
    }
} else {
    LogWarn "Skipping preprocessing (--SkipPreprocess)"
}

# ---------------------------------------------------------------------------
# STEP 3 : Build skill graphs (all scopes, all variants)
# ---------------------------------------------------------------------------
if (-not $SkipGraphs) {
    foreach ($cfg in @("configs/dataset_assist2012.yaml", "configs/dataset_junyi.yaml")) {
        Log "Build graphs: $cfg"
        & $Python -m src.graph.leakage_graphs `
            --dataset_config $cfg `
            --graph_config   configs/graph_default.yaml
        LogOK "Graphs built for $cfg"
    }
    Log "Graph statistics"
    & $Python -m src.graph.graph_stats
    LogOK "graph_statistics.csv saved"
} else {
    LogWarn "Skipping graph construction (--SkipGraphs)"
}

# ---------------------------------------------------------------------------
# STEP 4 : Baseline experiments  (EQ1 - overall KT performance)
# ---------------------------------------------------------------------------
if (-not $SkipBaselines) {
    Log "Step 4: Overall baseline experiments (DKT + GKT, train_only graphs)"
    & $Python -m src.experiments.run_overall
    LogOK "overall_performance.csv saved"
} else {
    LogWarn "Skipping baselines (--SkipBaselines)"
}

# ---------------------------------------------------------------------------
# STEP 5 : Graph relation ablation  (EQ2 - which relation matters?)
# ---------------------------------------------------------------------------
Log "Step 5: Graph relation ablation (all 8 GKT graph variants)"
& $Python -m src.experiments.run_ablation
LogOK "relation_ablation.csv saved"

# ---------------------------------------------------------------------------
# STEP 6 : Leakage analysis  (EQ3 - does full-data graph inflate AUC?)
# ---------------------------------------------------------------------------
Log "Step 6: Leakage analysis (train_only vs train_val vs full_data)"
& $Python -m src.experiments.run_leakage
LogOK "leakage_analysis.csv saved"

# ---------------------------------------------------------------------------
# STEP 7 : Sparse-skill evaluation  (EQ4 - does graph help sparse skills?)
# ---------------------------------------------------------------------------
Log "Step 7: Sparse-skill evaluation"
& $Python -m src.experiments.run_sparse_skill
LogOK "sparse_skill_results.csv saved"

# ---------------------------------------------------------------------------
# STEP 8 : Generate LaTeX tables for paper
# ---------------------------------------------------------------------------
Log "Step 8: Generate LaTeX tables"
& $Python -m src.experiments.make_tables
LogOK "LaTeX tables saved to paper_assets/tables/"

Log "=== PIPELINE COMPLETE ==="
Write-Host ""
Write-Host "Results summary:" -ForegroundColor White
Get-ChildItem results\tables\*.csv | Format-Table Name, LastWriteTime -AutoSize
