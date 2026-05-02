import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def build_similarity_edges(train_df, theta_sim=0.50, mode="question_distribution"):
    """
    Build similarity edges.
    Default mode: question_distribution
    Vectorize a skill based on its distribution across questions or students.
    """
    if mode == "question_distribution":
        # Rows: skills, Cols: questions, Values: correctness rate or count
        # For simplicity, count interactions
        crosstab = pd.crosstab(train_df['skill_id'], train_df['question_id'])
    elif mode == "student_performance_distribution":
        # Rows: skills, Cols: students, Values: average correctness
        crosstab = train_df.groupby(['skill_id', 'student_id'])['correct'].mean().unstack(fill_value=0)
    else:
        # Fallback
        crosstab = pd.crosstab(train_df['skill_id'], train_df['question_id'])
        
    skills = crosstab.index.tolist()
    matrix = crosstab.values
    
    sim_matrix = cosine_similarity(matrix)
    
    edges = []
    for i in range(len(skills)):
        for j in range(i + 1, len(skills)):
            sim = sim_matrix[i, j]
            if sim >= theta_sim:
                s_i, s_j = skills[i], skills[j]
                edges.append({
                    'src_skill_id': s_i,
                    'dst_skill_id': s_j,
                    'relation_type': 'sim',
                    'weight': sim,
                    'directed': 0
                })
                # Add symmetric edge
                edges.append({
                    'src_skill_id': s_j,
                    'dst_skill_id': s_i,
                    'relation_type': 'sim',
                    'weight': sim,
                    'directed': 0
                })
                
    return pd.DataFrame(edges)
