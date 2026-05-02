import argparse
import yaml
import pandas as pd
from pathlib import Path
import os

from .build_cooccurrence import build_cooccurrence_edges
from .build_similarity import build_similarity_edges
from .build_prerequisite import build_prerequisite_edges
from .build_multirelation import build_graph_variant

def build_leakage_graphs(dataset_config_path, graph_config_path):
    with open(dataset_config_path, "r") as f:
        d_config = yaml.safe_load(f)
    with open(graph_config_path, "r") as f:
        g_config = yaml.safe_load(f)
        
    dataset_name = d_config.get("dataset_name")
    processed_dir = Path(d_config.get("processed_data_path"))
    split_strategy = d_config.get("split_strategy", "learner")
    
    split_dir = processed_dir / split_strategy
    
    train_file = split_dir / "train.csv"
    valid_file = split_dir / "valid.csv"
    test_file = split_dir / "test.csv"
    
    train_df = pd.read_csv(train_file)
    valid_df = pd.read_csv(valid_file)
    test_df = pd.read_csv(test_file)
    
    scopes = {
        "train_only": train_df,
        "train_val": pd.concat([train_df, valid_df], ignore_index=True),
        "full_data": pd.concat([train_df, valid_df, test_df], ignore_index=True)
    }
    
    graphs_to_build = g_config.get("graphs_to_build", ["full"])
    
    theta_co = g_config.get("theta_co", 0.10)
    cooccurrence_mode = g_config.get("cooccurrence_mode", "same_question")
    
    theta_sim = g_config.get("theta_sim", 0.50)
    skill_vector_mode = g_config.get("skill_vector_mode", "question_distribution")
    
    theta_pre = g_config.get("theta_pre", 0.10)
    prerequisite_mode = g_config.get("prerequisite_mode", "inferred_candidate")
    
    for scope, scope_df in scopes.items():
        print(f"Building graphs for {dataset_name} using scope {scope}...")
        
        # Build individual relations
        co_edges = build_cooccurrence_edges(scope_df, theta_co, cooccurrence_mode)
        sim_edges = build_similarity_edges(scope_df, theta_sim, skill_vector_mode)
        pre_edges = build_prerequisite_edges(scope_df, theta_pre, prerequisite_mode)
        
        for variant in graphs_to_build:
            output_path = Path("graphs") / dataset_name / split_strategy / scope / f"{variant}.csv"
            build_graph_variant(pre_edges, sim_edges, co_edges, variant, output_path)
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--graph_config", type=str, required=True)
    args = parser.parse_args()
    build_leakage_graphs(args.dataset_config, args.graph_config)
