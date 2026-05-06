import pandas as pd
import numpy as np


def build_cooccurrence_edges(train_df, theta_co=0.10, mode="same_question"):
    """
    Build co-occurrence skill edges (undirected).

    After multi-skill 'explode', each question_id maps to exactly one skill,
    so 'same_question' yields no pairs.  We therefore automatically fall back
    to 'same_student' (skills co-observed within the same student's sequence).

    Weight formula:
        w_ij = count(c_i, c_j co-observed) / sqrt(count(c_i) * count(c_j))
    """
    # Detect empty or single-skill questions and switch mode accordingly
    effective_mode = mode
    if mode == "same_question":
        # Check if any question has >1 distinct skill
        multi = train_df.groupby("question_id")["skill_id"].nunique()
        if (multi > 1).sum() == 0:
            print("  [co-occurrence] same_question gives 0 pairs (exploded data). "
                  "Falling back to same_student mode.")
            effective_mode = "same_student"

    if effective_mode == "same_question":
        group_col = "question_id"
    else:
        group_col = "student_id"

    skill_counts = train_df["skill_id"].value_counts().to_dict()
    group_skills = train_df.groupby(group_col)["skill_id"].unique()

    co_counts = {}
    for skills in group_skills:
        unique_skills = sorted(set(skills))
        for i in range(len(unique_skills)):
            for j in range(i + 1, len(unique_skills)):
                pair = (unique_skills[i], unique_skills[j])
                co_counts[pair] = co_counts.get(pair, 0) + 1

    edges = []
    for (s_i, s_j), count in co_counts.items():
        c_i = skill_counts.get(s_i, 0)
        c_j = skill_counts.get(s_j, 0)
        if c_i == 0 or c_j == 0:
            continue
        w_ij = count / np.sqrt(c_i * c_j)
        if w_ij >= theta_co:
            edges.append({"src_skill_id": s_i, "dst_skill_id": s_j,
                          "relation_type": "co", "weight": w_ij, "directed": 0})
            edges.append({"src_skill_id": s_j, "dst_skill_id": s_i,
                          "relation_type": "co", "weight": w_ij, "directed": 0})

    return pd.DataFrame(edges)
