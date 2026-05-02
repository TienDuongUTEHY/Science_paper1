from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error, log_loss
import numpy as np
import json
import os

def compute_metrics(y_true, y_prob):
    """
    Compute KT metrics.
    y_true: array of 0s and 1s
    y_prob: array of probabilities [0, 1]
    """
    if len(np.unique(y_true)) < 2:
        auc = float('nan')
    else:
        auc = roc_auc_score(y_true, y_prob)
        
    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_prob))
    
    # NLL / Binary cross entropy
    # Add eps to prevent log(0)
    eps = 1e-15
    y_prob_clipped = np.clip(y_prob, eps, 1 - eps)
    nll = log_loss(y_true, y_prob_clipped)
    
    return {
        "auc": auc,
        "accuracy": acc,
        "rmse": rmse,
        "nll": nll
    }
    
def save_metrics(metrics, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)
