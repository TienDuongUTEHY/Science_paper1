import os
import yaml
import pandas as pd
import json
from pathlib import Path
from src.training.sparse_eval import compute_sparse_eval

def run_sparse_skill():
    with open("configs/experiment_matrix.yaml", "r") as f:
        matrix = yaml.safe_load(f)
        
    datasets = matrix.get("datasets", ["assist2012"])
    models = ["dkt", "gkt"]
    graphs = ["no_graph", "pre_only", "sim_only", "co_only", "full"]
    scopes = ["train_only", "full_data"]
    seeds = matrix.get("seeds", [42, 123, 2025])
    
    results = []
    
    for dataset in datasets:
        train_interactions_df = pd.read_csv(f"data/processed/{dataset}/learner/train.csv")
        
        for model in models:
            for scope in scopes:
                for graph in graphs:
                    if model == "dkt" and graph != "no_graph":
                        continue
                        
                    for seed in seeds:
                        pred_file = Path(f"results/predictions/{dataset}/learner/{model}/{scope}/{graph}/{seed}/test_predictions.csv")
                        
                        if pred_file.exists():
                            pred_df = pd.read_csv(pred_file)
                            sparse_metrics = compute_sparse_eval(pred_df, train_interactions_df)
                            
                            results.append({
                                "dataset": dataset,
                                "split": "learner",
                                "model": model,
                                "graph_scope": scope,
                                "graph": graph,
                                "seed": seed,
                                "overall_auc": sparse_metrics["overall_auc"],
                                "sparse_auc_50": sparse_metrics["sparse_auc_50"],
                                "sparse_auc_100": sparse_metrics["sparse_auc_100"],
                                "sparse_auc_200": sparse_metrics["sparse_auc_200"],
                                "frequent_auc_500": sparse_metrics["frequent_auc_500"]
                            })
                            
    if results:
        df = pd.DataFrame(results)
        out_dir = Path("results/tables")
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "sparse_skill_results.csv", index=False)
        print("Saved sparse_skill_results.csv")

if __name__ == "__main__":
    run_sparse_skill()
