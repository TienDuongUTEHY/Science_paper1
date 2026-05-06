import os
import sys
import subprocess
import yaml
import pandas as pd
import json
from pathlib import Path

def run_ablation():
    with open("configs/experiment_matrix.yaml", "r") as f:
        matrix = yaml.safe_load(f)
        
    datasets       = matrix.get("datasets", ["assist2012", "junyi"])
    split_template = matrix.get("split_template", "learner_seed{seed}")
    model          = "gkt"
    graphs         = matrix.get("ablations", ["no_graph", "pre_only", "sim_only", "co_only", "pre_sim", "pre_co", "sim_co", "full"])
    seeds          = matrix.get("seeds", [42, 43, 44])
    scope          = "train_only"
    
    results = []
    
    for dataset in datasets:
        for seed in seeds:
            split = split_template.format(seed=seed)
            split_dir = Path("data/processed") / dataset / split
            if not split_dir.exists():
                print(f"  [SKIP] {split_dir}")
                continue
            for graph in graphs:
                run_id = f"{dataset}_learner_{model}_{scope}_{graph}_seed{seed}"
                metrics_file = Path(f"results/metrics/{run_id}.json")
                
                if not metrics_file.exists():
                    cmd = [
                        sys.executable, "-m", "src.training.train",
                        "--dataset", dataset,
                        "--split",   split,
                        "--model",   model,
                        "--graph",   graph,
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
                        "graph": graph,
                        "seed": seed,
                        "auc": m.get("auc", 0),
                        "accuracy": m.get("accuracy", 0),
                        "rmse": m.get("rmse", 0),
                        "nll": m.get("nll", 0)
                    })
                    
    if results:
        df = pd.DataFrame(results)
        out_dir = Path("results/tables")
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "relation_ablation.csv", index=False)
        print("Saved relation_ablation.csv")

if __name__ == "__main__":
    run_ablation()
