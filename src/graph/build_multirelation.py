import pandas as pd
import os
from pathlib import Path

# Relation keywords present in each variant name
_VARIANT_RELATIONS = {
    "no_graph": [],
    "pre_only": ["pre"],
    "sim_only": ["sim"],
    "co_only":  ["co"],
    "pre_sim":  ["pre", "sim"],
    "pre_co":   ["pre", "co"],
    "sim_co":   ["sim", "co"],
    "full":     ["pre", "sim", "co"],
}

def build_graph_variant(pre_edges, sim_edges, co_edges, variant, output_path):
    """
    Build graph variant from selected relation types.
    Supported variants: no_graph, pre_only, sim_only, co_only,
                        pre_sim, pre_co, sim_co, full
    """
    relation_map = {
        "pre": pre_edges,
        "sim": sim_edges,
        "co":  co_edges,
    }

    relations = _VARIANT_RELATIONS.get(variant, [])
    dfs_to_concat = []

    for rel in relations:
        edges = relation_map.get(rel)
        if edges is not None and not edges.empty:
            dfs_to_concat.append(edges)

    if dfs_to_concat:
        final_df = pd.concat(dfs_to_concat, ignore_index=True)
        final_df.drop_duplicates(inplace=True)
    else:
        final_df = pd.DataFrame(
            columns=['src_skill_id', 'dst_skill_id', 'relation_type', 'weight', 'directed']
        )

    os.makedirs(Path(output_path).parent, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"  [{variant}] {len(final_df)} edges -> {output_path}")
    return final_df
