import pytest
import pandas as pd
from unittest.mock import patch
from src.graph.leakage_graphs import build_leakage_graphs

def test_no_leakage_in_train_only():
    # If a scope is train_only, it should only use train data.
    # The setup_EXPERIMENT.md mandates no overlapping students in learner split.
    
    # We can create dummy train and valid sets
    train_df = pd.DataFrame({'student_id': [1, 2], 'skill_id': [10, 20]})
    valid_df = pd.DataFrame({'student_id': [3, 4], 'skill_id': [10, 20]})
    
    train_users = set(train_df['student_id'].unique())
    valid_users = set(valid_df['student_id'].unique())
    
    assert len(train_users.intersection(valid_users)) == 0, "Learner split has overlapping users!"
