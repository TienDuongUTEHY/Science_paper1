import pandas as pd
import numpy as np

def build_cooccurrence_edges(train_df, theta_co=0.10, mode="same_question"):
    """
    Build co-occurrence edges.
    Default mode: same_question. Two skills co-occur if they are in the same question.
    Wait, in our dataset preprocess, a question has multiple skills if we exploded it.
    If we didn't, or if questions map 1:1, we could just look at same session.
    But let's assume same_question means they share the same question_id.
    """
    if mode == "same_question":
        # Group by question_id to find co-occurring skills
        q_skills = train_df.groupby('question_id')['skill_id'].unique()
    else:
        # Default fallback, maybe same user session. For simplicity, just use same user
        q_skills = train_df.groupby('student_id')['skill_id'].unique()
        
    skill_counts = train_df['skill_id'].value_counts().to_dict()
    
    co_counts = {}
    for skills in q_skills:
        skills = sorted(list(set(skills)))
        for i in range(len(skills)):
            for j in range(i + 1, len(skills)):
                pair = (skills[i], skills[j])
                co_counts[pair] = co_counts.get(pair, 0) + 1
                
    edges = []
    for (s_i, s_j), count in co_counts.items():
        # w_ij = count(c_i, c_j) / sqrt(count(c_i) * count(c_j))
        c_i = skill_counts.get(s_i, 0)
        c_j = skill_counts.get(s_j, 0)
        
        if c_i == 0 or c_j == 0:
            continue
            
        w_ij = count / np.sqrt(c_i * c_j)
        
        if w_ij >= theta_co:
            edges.append({
                'src_skill_id': s_i,
                'dst_skill_id': s_j,
                'relation_type': 'co',
                'weight': w_ij,
                'directed': 0
            })
            # Add symmetric edge
            edges.append({
                'src_skill_id': s_j,
                'dst_skill_id': s_i,
                'relation_type': 'co',
                'weight': w_ij,
                'directed': 0
            })
            
    return pd.DataFrame(edges)
