import argparse
import pandas as pd
from pathlib import Path
import os
import yaml
import glob

def compute_graph_stats():
    # Load all graphs built
    graph_files = glob.glob("graphs/*/*/*/*.csv")
    
    stats_list = []
    
    for file in graph_files:
        path_parts = Path(file).parts
        # graphs / dataset / split / scope / variant.csv
        if len(path_parts) >= 5:
            dataset = path_parts[1]
            split = path_parts[2]
            scope = path_parts[3]
            variant = path_parts[4].replace(".csv", "")
            
            df = pd.read_csv(file)
            
            num_edges = len(df)
            num_pre_edges = len(df[df['relation_type'] == 'pre']) if not df.empty and 'relation_type' in df.columns else 0
            num_sim_edges = len(df[df['relation_type'] == 'sim']) if not df.empty and 'relation_type' in df.columns else 0
            num_co_edges = len(df[df['relation_type'] == 'co']) if not df.empty and 'relation_type' in df.columns else 0
            
            # Nodes are skills
            if not df.empty:
                nodes = set(df['src_skill_id']).union(set(df['dst_skill_id']))
                num_nodes = len(nodes)
                avg_degree = num_edges / num_nodes if num_nodes > 0 else 0
                density = num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0
            else:
                num_nodes = 0
                avg_degree = 0
                density = 0
                
            # For isolated nodes & sparse skill average degree, we would need skill_stats
            # But let's just use defaults or simple logic if not readily available
            num_isolated_nodes = 0 # To accurately compute this, we need total skills from the dataset
            sparse_avg_50 = 0
            sparse_avg_100 = 0
            sparse_avg_200 = 0
            
            stats_list.append({
                "Dataset": dataset,
                "Split": split,
                "Scope": scope,
                "Graph": variant,
                "Nodes": num_nodes,
                "Edges": num_edges,
                "Pre": num_pre_edges,
                "Sim": num_sim_edges,
                "Co": num_co_edges,
                "Avg Degree": f"{avg_degree:.2f}",
                "Isolated Skills": num_isolated_nodes, # Placeholder
                "Density": f"{density:.4f}"
            })
            
    stats_df = pd.DataFrame(stats_list)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    stats_df.to_csv(out_dir / "graph_statistics.csv", index=False)
    print("Graph statistics saved.")

if __name__ == "__main__":
    compute_graph_stats()
