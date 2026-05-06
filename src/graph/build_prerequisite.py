import pandas as pd
import numpy as np
from collections import defaultdict
from .cycle_removal import remove_cycles


def build_prerequisite_edges(train_df, theta_pre=0.10, mode="inferred_candidate"):
    """
    Build prerequisite edges (directed).

    score(c_i -> c_j) = count(c_i before c_j across all students)
                        / count(c_i and c_j co-observed across all students)

    Memory-efficient: iterates over each student's UNIQUE skill pairs
    instead of doing a full self-join (which explodes for 16M rows).
    """
    if mode == "ground_truth":
        print("Warning: ground_truth mode not implemented. Falling back to inferred_candidate.")
        mode = "inferred_candidate"

    if mode != "inferred_candidate":
        raise ValueError(f"Unknown prerequisite mode: {mode}")

    print("  Building prerequisite edges (chunked per-student) ...")

    # Work at skill level only — deduplicate interactions per student per skill
    # to get first-occurrence ordering (reduces data size dramatically)
    df = train_df[["student_id", "skill_id"]].copy()

    # For each student, get the ordered list of UNIQUE skills (first-seen order)
    df["pos"] = df.groupby("student_id").cumcount()
    first_pos = (
        df.groupby(["student_id", "skill_id"])["pos"]
        .min()
        .reset_index()
        .sort_values(["student_id", "pos"])
    )

    before_counts = defaultdict(int)
    co_counts     = defaultdict(int)

    # Group by student and process skill ordering
    for _, grp in first_pos.groupby("student_id"):
        skills = grp["skill_id"].tolist()
        n = len(skills)
        # For each pair (s_i earlier, s_j later)
        for i in range(n):
            for j in range(i + 1, n):
                s_i, s_j = skills[i], skills[j]
                before_counts[(s_i, s_j)] += 1
                co_counts[(s_i, s_j)]     += 1
                co_counts[(s_j, s_i)]     += 1

    print(f"  Scoring {len(before_counts):,} directed skill pairs ...")

    edges = []
    for (s_i, s_j), b_count in before_counts.items():
        co_count = co_counts.get((s_i, s_j), 0)
        if co_count == 0:
            continue
        score = b_count / co_count
        if score >= theta_pre:
            edges.append({
                "src_skill_id": s_i,
                "dst_skill_id": s_j,
                "relation_type": "pre",
                "weight": float(score),
                "directed": 1,
            })

    print(f"  Found {len(edges)} candidate prerequisite edges before cycle removal.")
    acyclic_edges = remove_cycles(edges)
    print(f"  After cycle removal: {len(acyclic_edges)} prerequisite edges.")
    return pd.DataFrame(acyclic_edges)
