import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np

def compute_sparse_eval(predictions_df, train_interactions_df):
    """
    predictions_df: cols [student_id, question_id, skill_id, y_true, y_prob, timestamp]
    train_interactions_df: train set to compute skill frequencies
    """
    # 1. Compute skill frequencies from train set
    skill_counts = train_interactions_df['skill_id'].value_counts()
    
    sparse_50 = skill_counts[skill_counts < 50].index
    sparse_100 = skill_counts[skill_counts < 100].index
    sparse_200 = skill_counts[skill_counts < 200].index
    frequent_500 = skill_counts[skill_counts > 500].index
    
    # Helper for safe AUC
    def safe_auc(df):
        if len(df) == 0 or len(df['y_true'].unique()) < 2:
            return float('nan')
        return roc_auc_score(df['y_true'], df['y_prob'])
        
    overall_auc = safe_auc(predictions_df)
    
    sparse_auc_50 = safe_auc(predictions_df[predictions_df['skill_id'].isin(sparse_50)])
    sparse_auc_100 = safe_auc(predictions_df[predictions_df['skill_id'].isin(sparse_100)])
    sparse_auc_200 = safe_auc(predictions_df[predictions_df['skill_id'].isin(sparse_200)])
    frequent_auc_500 = safe_auc(predictions_df[predictions_df['skill_id'].isin(frequent_500)])
    
    return {
        "overall_auc": overall_auc,
        "sparse_auc_50": sparse_auc_50,
        "sparse_auc_100": sparse_auc_100,
        "sparse_auc_200": sparse_auc_200,
        "frequent_auc_500": frequent_auc_500
    }
