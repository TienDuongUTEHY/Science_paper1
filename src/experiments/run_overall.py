"""
src/experiments/run_overall.py
Run overall KT performance experiments.

For each (dataset, seed):
  - split dir = learner_seed{seed}   (70/10/20, seeded shuffle)
  - models    = DKT (no_graph) + GKT (no_graph, pre_only, co_only, full)
  - graph scope = train_only (no leakage baseline)

Results aggregated → results/tables/overall_performance.csv
"""
import os
import sys
import subprocess
import yaml
import json
import pandas as pd
from pathlib import Path


def run_overall():
    with open("configs/experiment_matrix.yaml", "r") as f:
        matrix = yaml.safe_load(f)

    datasets        = matrix.get("datasets", ["assist2012", "junyi"])
    seeds           = matrix.get("seeds", [42, 43, 44])
    models          = matrix.get("models", ["dkt", "gkt"])
    graphs          = matrix.get("graphs", ["no_graph", "pre_only", "co_only", "full"])
    scope           = "train_only"
    split_template  = matrix.get("split_template", "learner_seed{seed}")

    # Count total runs
    total = sum(
        1 for ds in datasets for seed in seeds for m in models
        for g in (graphs if m == "gkt" else ["no_graph"])
    )
    done = 0
    results = []

    for dataset in datasets:
        for seed in seeds:
            split = split_template.format(seed=seed)

            # Check split dir exists
            split_dir = Path("data/processed") / dataset / split
            if not split_dir.exists():
                print(f"  [SKIP] Split not found: {split_dir}")
                continue

            for model in models:
                graph_list = graphs if model == "gkt" else ["no_graph"]

                for graph in graph_list:
                    done += 1
                    run_id = f"{dataset}_{split}_{model}_{scope}_{graph}_seed{seed}"
                    metrics_file = Path(f"results/metrics/{run_id}.json")

                    if metrics_file.exists():
                        print(f"[{done}/{total}] Cached: {run_id}")
                    else:
                        print(f"[{done}/{total}] Running: {run_id}")
                        cmd = [
                            sys.executable, "-m", "src.training.train",
                            "--dataset",     dataset,
                            "--split",       split,
                            "--model",       model,
                            "--graph",       graph,
                            "--graph_scope", scope,
                            "--seed",        str(seed),
                            "--config",      f"configs/model_{model}.yaml",
                        ]
                        subprocess.run(cmd, check=False)

                    if metrics_file.exists():
                        with open(metrics_file) as f:
                            m = json.load(f)
                        results.append({
                            "Dataset":  dataset,
                            "Split":    split,
                            "Seed":     seed,
                            "Model":    model,
                            "Graph":    graph,
                            "Scope":    scope,
                            "AUC":      m.get("auc", 0),
                            "Accuracy": m.get("accuracy", 0),
                            "RMSE":     m.get("rmse", 0),
                            "NLL":      m.get("nll", 0),
                        })

    if results:
        df = pd.DataFrame(results)
        out_dir = Path("results/tables")
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "overall_performance.csv", index=False)
        print(f"\nSaved overall_performance.csv  ({len(df)} rows)")

        # Quick summary: mean ± std per (Dataset, Model, Graph)
        agg = (
            df.groupby(["Dataset", "Model", "Graph"])
            .agg(AUC_mean=("AUC", "mean"), AUC_std=("AUC", "std"),
                 ACC_mean=("Accuracy", "mean"), RMSE_mean=("RMSE", "mean"))
            .reset_index()
        )
        print("\n=== Overall Performance Summary ===")
        print(agg.to_string(index=False))


if __name__ == "__main__":
    run_overall()
