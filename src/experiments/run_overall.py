import os
import subprocess
import yaml
import pandas as pd
import json
from pathlib import Path

def run_overall():
    with open("configs/experiment_matrix.yaml", "r") as f:
        matrix = yaml.safe_load(f)
        
    datasets = matrix.get("datasets", ["assist2012"])
    models = ["dkt", "gkt"]
    graphs = ["no_graph", "pre_only", "sim_only", "co_only", "full"]
    seeds = matrix.get("seeds", [42, 123, 2025])
    scope = "train_only"
    
    results = []
    
    for dataset in datasets:
        for model in models:
            for graph in graphs:
                # DKT doesn't need graph loops, but we run it once per dataset
                if model == "dkt" and graph != "no_graph":
                    continue
                    
                for seed in seeds:
                    run_id = f"{dataset}_learner_{model}_{scope}_{graph}_seed{seed}"
                    metrics_file = Path(f"results/metrics/{run_id}.json")
                    
                    if not metrics_file.exists():
                        cmd = [
                            "python", "-m", "src.training.train",
                            "--dataset", dataset,
                            "--model", model,
                            "--graph", graph,
                            "--graph_scope", scope,
                            "--seed", str(seed),
                            "--config", f"configs/model_{model}.yaml"
                        ]
                        print("Running:", " ".join(cmd))
                        subprocess.run(cmd)
                        
                    if metrics_file.exists():
                        with open(metrics_file, "r") as f:
                            m = json.load(f)
                        results.append({
                            "Dataset": dataset,
                            "Model": model,
                            "Graph": graph,
                            "Seed": seed,
                            "AUC": m.get("auc", 0),
                            "Accuracy": m.get("accuracy", 0),
                            "RMSE": m.get("rmse", 0)
                        })
                        
    if results:
        df = pd.DataFrame(results)
        # Calculate mean/std
        grouped = df.groupby(["Dataset", "Model", "Graph"]).agg({"AUC": ["mean", "std"], "Accuracy": ["mean", "std"], "RMSE": ["mean", "std"]}).reset_index()
        
        # Flatten columns
        grouped.columns = ['_'.join(col).strip() if col[1] else col[0] for col in grouped.columns.values]
        
        out_dir = Path("results/tables")
        out_dir.mkdir(parents=True, exist_ok=True)
        grouped.to_csv(out_dir / "overall_performance.csv", index=False)
        print("Saved overall_performance.csv")

if __name__ == "__main__":
    run_overall()
