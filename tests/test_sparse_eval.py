import pytest
import pandas as pd
import numpy as np
from src.training.sparse_eval import compute_sparse_eval

def test_sparse_eval_nan():
    # If there is only one class in the predictions, AUC should be NaN
    train_interactions = pd.DataFrame({'skill_id': [1, 1, 1, 1, 1, 2, 2]})
    
    # All true labels are 1 for skill 1
    predictions = pd.DataFrame({
        'skill_id': [1, 1, 2, 2],
        'y_true': [1, 1, 0, 1],
        'y_prob': [0.9, 0.8, 0.1, 0.9]
    })
    
    res = compute_sparse_eval(predictions, train_interactions)
    assert np.isnan(res['sparse_auc_50']) == False # For overall, it has both 0 and 1
    # For skill 1, it only has 1, so if we compute AUC for skill 1 only it would be NaN.
    # Our function aggregates all skills within the <50 group.
    # In this case both 1 and 2 are <50, so group has both 0 and 1.
    assert np.isnan(res['sparse_auc_50']) == False
