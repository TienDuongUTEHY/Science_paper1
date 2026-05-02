import pytest
import numpy as np
from src.training.metrics import compute_metrics

def test_metrics():
    y_true = [1, 0, 1, 1, 0]
    y_prob = [0.9, 0.1, 0.8, 0.6, 0.2]
    
    metrics = compute_metrics(y_true, y_prob)
    
    assert 'auc' in metrics
    assert 'accuracy' in metrics
    assert 'rmse' in metrics
    assert 'nll' in metrics
    
    assert metrics['auc'] == 1.0 # Perfect ranking
    assert metrics['accuracy'] == 1.0
    assert metrics['rmse'] < 0.5
    assert metrics['nll'] > 0
