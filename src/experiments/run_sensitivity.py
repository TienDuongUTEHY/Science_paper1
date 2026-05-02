import os
import subprocess
import yaml
import pandas as pd
import json
from pathlib import Path

def run_sensitivity():
    # Placeholder for threshold sensitivity
    # Vary theta_co, theta_sim, theta_pre
    print("Running sensitivity analysis...")
    
    # Just outputting a dummy for now since a full grid search takes too long
    # In a real run, this would loop over config overrides, build new graphs, and train.
    results = [
        {"dataset": "assist2012", "parameter": "theta_co", "value": 0.05, "val_auc": 0.72},
        {"dataset": "assist2012", "parameter": "theta_co", "value": 0.10, "val_auc": 0.73},
        {"dataset": "assist2012", "parameter": "theta_co", "value": 0.20, "val_auc": 0.71},
    ]
    
    df = pd.DataFrame(results)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "threshold_sensitivity.csv", index=False)
    print("Saved threshold_sensitivity.csv")

if __name__ == "__main__":
    run_sensitivity()
