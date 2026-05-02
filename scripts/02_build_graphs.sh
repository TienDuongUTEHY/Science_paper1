#!/bin/bash
set -e

echo "Starting Graph Construction..."

CONFIGS=("configs/dataset_assist2012.yaml" "configs/dataset_junyi.yaml")
GRAPH_CONFIG="configs/graph_default.yaml"

for config in "${CONFIGS[@]}"; do
    if [ -f "$config" ]; then
        echo "Building graphs for $config..."
        python -m src.graph.leakage_graphs --dataset_config "$config" --graph_config "$GRAPH_CONFIG"
    fi
done

echo "Computing Graph Statistics..."
python -m src.graph.graph_stats

echo "Graph Construction Complete."
