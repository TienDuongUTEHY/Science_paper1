import pandas as pd
import os
from pathlib import Path

def build_graph_variant(pre_edges, sim_edges, co_edges, variant, output_path):
    """
    Build graph variant from selected relation types.
    variants: no_graph, pre_only, sim_only, co_only, pre_sim, pre_co, sim_co, full
    """
    dfs_to_concat = []
    
    if variant == "no_graph":
        # Empty graph
        dfs_to_concat.append(pd.DataFrame(columns=['src_skill_id', 'dst_skill_id', 'relation_type', 'weight', 'directed']))
    else:
        if "pre" in variant and pre_edges is not None and not pre_edges.empty:
            dfs_to_concat.append(pre_edges)
        if "sim" in variant and sim_edges is not None and not sim_edges.empty:
            dfs_to_concat.append(sim_edges)
        if "co" in variant and co_edges is not None and not co_edges.empty:
            dfs_to_concat.append(co_edges)
            
        if variant == "full":
            if pre_edges is not None and not pre_edges.empty: dfs_to_concat.append(pre_edges)
            if sim_edges is not None and not sim_edges.empty: dfs_to_concat.append(sim_edges)
            if co_edges is not None and not co_edges.empty: dfs_to_concat.append(co_edges)
            
    if dfs_to_concat:
        final_df = pd.concat(dfs_to_concat, ignore_index=True)
        # remove exact duplicates if any
        final_df.drop_duplicates(inplace=True)
    else:
        final_df = pd.DataFrame(columns=['src_skill_id', 'dst_skill_id', 'relation_type', 'weight', 'directed'])
        
    os.makedirs(Path(output_path).parent, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    return final_df
