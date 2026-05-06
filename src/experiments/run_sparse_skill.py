"""
src/experiments/run_sparse_skill.py
Compute sparse-skill AUC by reading saved test predictions and skill_stats.
"""
import sys
import json
import yaml
import pandas as pd
from pathlib import Path


def run_sparse_skill():
    with open("configs/experiment_matrix.yaml", "r") as f:
        matrix = yaml.safe_load(f)

    datasets = matrix.get("datasets", ["assist2012"])
    split    = matrix.get("split", "learner")
    models   = matrix.get("models", ["dkt", "gkt"])
    graphs   = matrix.get("graphs", ["no_graph", "pre_only", "co_only", "full"])
    seeds    = matrix.get("seeds", [42, 43, 44])
    scope    = "train_only"
    thresholds = [50, 100, 200]

    rows = []
    for dataset in datasets:
        skill_stats_path = Path("data/processed") / dataset / split / "skill_stats.csv"
        if not skill_stats_path.exists():
            print(f"  [WARN] skill_stats not found: {skill_stats_path}")
            continue
        skill_stats = pd.read_csv(skill_stats_path)

        for model in models:
            graph_list = graphs if model == "gkt" else ["no_graph"]
            for graph in graph_list:
                for seed in seeds:
                    run_id = f"{dataset}_{split}_{model}_{scope}_{graph}_seed{seed}"
                    pred_path = (Path("results/predictions") / dataset / split /
                                 model / scope / graph / str(seed) / "test_predictions.csv")
                    if not pred_path.exists():
                        continue

                    preds = pd.read_csv(pred_path)
                    preds = preds.merge(
                        skill_stats[["skill_id", "interaction_count"]],
                        on="skill_id", how="left"
                    )

                    from sklearn.metrics import roc_auc_score

                    row = {
                        "dataset": dataset, "split": split, "model": model,
                        "graph": graph, "scope": scope, "seed": seed,
                        "auc_all": None,
                    }
                    try:
                        row["auc_all"] = roc_auc_score(preds["y_true"], preds["y_prob"])
                    except Exception:
                        pass

                    for thr in thresholds:
                        sparse = preds[preds["interaction_count"] < thr]
                        key = f"auc_sparse_{thr}"
                        if len(sparse) > 0 and sparse["y_true"].nunique() == 2:
                            try:
                                row[key] = roc_auc_score(sparse["y_true"], sparse["y_prob"])
                            except Exception:
                                row[key] = None
                        else:
                            row[key] = None
                    rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        out = Path("results/tables")
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "sparse_skill_results.csv", index=False)
        print(f"Saved sparse_skill_results.csv  ({len(df)} rows)")
    else:
        print("No predictions found yet.")


if __name__ == "__main__":
    run_sparse_skill()
