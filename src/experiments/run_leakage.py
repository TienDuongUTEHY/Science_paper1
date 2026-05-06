import os
import sys
import subprocess
import yaml
import pandas as pd
import json
from pathlib import Path

def run_leakage():
    with open("configs/experiment_matrix.yaml", "r") as f:
        matrix = yaml.safe_load(f)
        
    datasets = matrix.get("datasets", ["assist2012"])
    split    = matrix.get("split", "learner")
    model    = "gkt"
    graph    = "full"
    scopes   = matrix.get("scopes", ["train_only", "train_val", "full_data"])
    seeds    = matrix.get("seeds", [42, 43, 44])
    
    results = []
    
    for dataset in datasets:
        for scope in scopes:
            for seed in seeds:
                run_id = f"{dataset}_learner_{model}_{scope}_{graph}_seed{seed}"
                metrics_file = Path(f"results/metrics/{run_id}.json")
                
                if not metrics_file.exists():
                    cmd = [
                        sys.executable, "-m", "src.training.train",
                        "--dataset",     dataset,
                        "--split",       split,
                        "--model",       model,
                        "--graph",       graph,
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
                        "dataset": dataset,
                        "split": "learner",
                        "model": model,
                        "graph_scope": scope,
                        "seed": seed,
                        "auc": m.get("auc", 0),
                        # Placeholder for sparse_auc_100, which is normally computed by run_sparse_skill
                        "sparse_auc_100": 0 
                    })
                    
    if results:
        df = pd.DataFrame(results)
        
        # Calculate delta
        # We need to compute delta_auc_vs_train_only
        # For simplicity, we just save the raw results here and let a table script do deltas if needed,
        # or do it now.
        
        out_dir = Path("results/tables")
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "leakage_analysis.csv", index=False)
        print("Saved leakage_analysis.csv")

if __name__ == "__main__":
    run_leakage()
