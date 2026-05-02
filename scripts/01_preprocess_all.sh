#!/bin/bash
set -e

echo "Starting Data Preprocessing Pipeline..."

# CONFIGS
CONFIGS=("configs/dataset_assist2012.yaml" "configs/dataset_junyi.yaml")

for config in "${CONFIGS[@]}"; do
    if [ -f "$config" ]; then
        echo "Processing $config..."
        
        # 1. Preprocess
        python -m src.data.preprocess --config "$config"
        
        # 2. Split
        python -m src.data.split --config "$config"
        
        # 3. Stats
        python -m src.data.skill_stats --config "$config"
        
    else
        echo "Config file not found: $config"
    fi
done

echo "Data Preprocessing Complete."
