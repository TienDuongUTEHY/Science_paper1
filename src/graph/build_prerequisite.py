import pandas as pd
from .cycle_removal import remove_cycles

def build_prerequisite_edges(train_df, theta_pre=0.10, mode="inferred_candidate"):
    """
    Build prerequisite edges.
    Default mode: inferred_candidate
    score(c_i -> c_j) = count(c_i before c_j) / count(c_i and c_j co-observed)
    """
    if mode == "ground_truth":
        print("Warning: ground_truth mode not implemented for prerequisite. Falling back to inferred_candidate.")
        mode = "inferred_candidate"
        
    if mode == "inferred_candidate":
        # Group interactions by student
        student_seqs = train_df.groupby('student_id')['skill_id'].apply(list)
        
        before_counts = {}
        co_counts = {}
        
        for seq in student_seqs:
            seen = set()
            for i in range(len(seq)):
                s_j = seq[i]
                for s_i in seen:
                    if s_i != s_j:
                        pair_before = (s_i, s_j)
                        before_counts[pair_before] = before_counts.get(pair_before, 0) + 1
                        
                        pair_co1 = (s_i, s_j)
                        pair_co2 = (s_j, s_i)
                        # We only increment co_observed once per pair of distinct skills per student, 
                        # or per occurrence. The prompt says "co-observed" meaning they appear in the same sequence.
                        co_counts[pair_co1] = co_counts.get(pair_co1, 0) + 1
                        co_counts[pair_co2] = co_counts.get(pair_co2, 0) + 1
                seen.add(s_j)
                
        edges = []
        for (s_i, s_j), b_count in before_counts.items():
            co_count = co_counts.get((s_i, s_j), 0)
            if co_count == 0:
                continue
                
            score = b_count / co_count
            
            if score >= theta_pre:
                edges.append({
                    'src_skill_id': s_i,
                    'dst_skill_id': s_j,
                    'relation_type': 'pre',
                    'weight': score,
                    'directed': 1
                })
                
        # Remove cycles to ensure DAG
        acyclic_edges = remove_cycles(edges)
        
        return pd.DataFrame(acyclic_edges)
