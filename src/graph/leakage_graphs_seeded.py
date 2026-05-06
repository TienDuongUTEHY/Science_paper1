"""
src/graph/leakage_graphs_seeded.py
====================================
Wrapper for leakage_graphs that accepts --seed to determine
the per-seed split directory (learner_seed{seed}).
"""
import argparse
import time
import yaml
import pandas as pd
from pathlib import Path

from .build_cooccurrence import build_cooccurrence_edges
from .build_similarity import build_similarity_edges
from .build_prerequisite import build_prerequisite_edges
from .build_multirelation import build_graph_variant


def build_graphs_seeded(dataset_config_path: str, graph_config_path: str, seed: int):
    with open(dataset_config_path) as f:
        d_config = yaml.safe_load(f)
    with open(graph_config_path) as f:
        g_config = yaml.safe_load(f)

    dataset_name  = d_config["dataset_name"]
    processed_dir = Path(d_config["processed_data_path"])
    split_name    = f"learner_seed{seed}"
    split_dir     = processed_dir / split_name

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Split directory not found: {split_dir}\n"
            "Run `python -m src.data.split_multiseed --seeds {seed}` first."
        )

    print(f"\n=== Building graphs for [{dataset_name} / {split_name}] ===")

    train_df = pd.read_parquet(split_dir / "train.parquet") if (split_dir / "train.parquet").exists() \
               else pd.read_csv(split_dir / "train.csv")
    valid_df = pd.read_parquet(split_dir / "valid.parquet") if (split_dir / "valid.parquet").exists() \
               else pd.read_csv(split_dir / "valid.csv")
    test_df  = pd.read_parquet(split_dir / "test.parquet")  if (split_dir / "test.parquet").exists() \
               else pd.read_csv(split_dir / "test.csv")

    scopes = {
        "train_only": train_df,
        "train_val":  pd.concat([train_df, valid_df], ignore_index=True),
        "full_data":  pd.concat([train_df, valid_df, test_df], ignore_index=True),
    }

    graphs_to_build   = g_config.get("graphs_to_build", ["no_graph", "pre_only", "co_only", "full"])
    theta_co          = g_config.get("theta_co", 0.10)
    cooccurrence_mode = g_config.get("cooccurrence_mode", "same_question")
    theta_sim         = g_config.get("theta_sim", 0.50)
    skill_vector_mode = g_config.get("skill_vector_mode", "question_distribution")
    theta_pre         = g_config.get("theta_pre", 0.10)
    prerequisite_mode = g_config.get("prerequisite_mode", "inferred_candidate")

    for scope_name, scope_df in scopes.items():
        t0 = time.time()
        print(f"\n--- Scope: {scope_name}  ({len(scope_df):,} rows) ---")

        print(" Building co-occurrence edges ...")
        co_edges  = build_cooccurrence_edges(scope_df, theta_co, cooccurrence_mode)
        print(f"  co_edges: {len(co_edges)}")

        print(" Building similarity edges ...")
        sim_edges = build_similarity_edges(scope_df, theta_sim, skill_vector_mode)
        print(f"  sim_edges: {len(sim_edges)}")

        print(" Building prerequisite edges ...")
        pre_edges = build_prerequisite_edges(scope_df, theta_pre, prerequisite_mode)
        print(f"  pre_edges: {len(pre_edges)}")

        print(" Assembling variants ...")
        for variant in graphs_to_build:
            out_path = (Path("graphs") / dataset_name / split_name / scope_name / f"{variant}.csv")
            build_graph_variant(pre_edges, sim_edges, co_edges, variant, out_path)

        print(f"  Scope [{scope_name}] done in {time.time()-t0:.1f}s")

    print(f"\n=== Graphs complete for [{dataset_name} / {split_name}] ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_config", required=True)
    parser.add_argument("--graph_config",   required=True)
    parser.add_argument("--seed",           type=int, required=True)
    args = parser.parse_args()
    build_graphs_seeded(args.dataset_config, args.graph_config, args.seed)
