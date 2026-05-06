###############################################################################
#  run_everything.ps1
#  Execute the entire KT experiment pipeline end-to-end
#  - Preprocesses datasets
#  - Generates 70/10/20 multi-seed splits
#  - Builds graphs for each seed
#  - Runs parallel training (Overall, Ablation, Leakage)
#  - Computes sparse skill AUCs
#  - Generates final LaTeX tables
###############################################################################

param(
    [switch]$SkipPreprocess,
    [switch]$SkipSplits,
    [switch]$SkipGraphs,
    [switch]$SkipTrain
)

$Python = ".\venv\Scripts\python.exe"
$ErrorActionPreference = "Continue"

function Log($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "`n========================================================" -ForegroundColor Cyan
    Write-Host "[$ts] $msg" -ForegroundColor Cyan
    Write-Host "========================================================" -ForegroundColor Cyan
}
function LogStep($msg) { Write-Host "  -> $msg" -ForegroundColor Green }

Log "STARTING KNOWLEDGE TRACING END-TO-END PIPELINE"

# ── 1. Preprocess raw data ──────────────────────────────────────────
if (-not $SkipPreprocess) {
    Log "STEP 1: PREPROCESS DATASETS"
    & $Python -m src.data.preprocess --config configs/dataset_assist2012.yaml
    & $Python -m src.data.preprocess --config configs/dataset_junyi.yaml
    LogStep "Preprocessing complete."
}

# ── 2. Create Multi-Seed Splits ─────────────────────────────────────
if (-not $SkipSplits) {
    Log "STEP 2: GENERATE MULTI-SEED SPLITS (70/10/20)"
    & $Python -m src.data.split_multiseed --seeds 42 43 44
    LogStep "Splits generated."
}

# ── 3. Build Graphs ─────────────────────────────────────────────────
if (-not $SkipGraphs) {
    Log "STEP 3: BUILD GRAPHS FOR EACH SEED"
    $Datasets = @("assist2012", "junyi")
    $Seeds = @(42, 43, 44)
    foreach ($ds in $Datasets) {
        $cfg = "configs/dataset_${ds}.yaml"
        foreach ($seed in $Seeds) {
            Write-Host "Building graphs for $ds (Seed: $seed)..."
            & $Python -m src.graph.leakage_graphs_seeded `
                --dataset_config $cfg `
                --graph_config configs/graph_default.yaml `
                --seed $seed
        }
    }
    & $Python -m src.graph.graph_stats
    LogStep "Graphs built & statistics generated."
}

# ── 4. Parallel Training ────────────────────────────────────────────
if (-not $SkipTrain) {
    Log "STEP 4: PARALLEL TRAINING - OVERALL BASELINES"
    & $Python src/experiments/run_parallel.py --mode overall
    LogStep "Overall training complete."

    Log "STEP 5: PARALLEL TRAINING - GRAPH ABLATIONS"
    & $Python src/experiments/run_parallel.py --mode ablation
    LogStep "Ablation training complete."

    Log "STEP 6: PARALLEL TRAINING - LEAKAGE ANALYSIS"
    & $Python src/experiments/run_parallel.py --mode leakage
    LogStep "Leakage training complete."
}

# ── 5. Evaluation & Formatting ──────────────────────────────────────
Log "STEP 7: SPARSE-SKILL EVALUATION"
& $Python -m src.experiments.run_sparse_skill
LogStep "Sparse skill evaluation complete."

Log "STEP 8: GENERATE FINAL LATEX TABLES"
& $Python -m src.experiments.make_tables
LogStep "LaTeX tables generated in paper_assets/tables/."

Log "PIPELINE COMPLETED SUCCESSFULLY!"
Get-ChildItem results\tables\*.csv | Format-Table Name, Length, LastWriteTime -AutoSize
