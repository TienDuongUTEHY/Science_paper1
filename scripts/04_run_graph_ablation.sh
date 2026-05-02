#!/bin/bash
set -e

echo "Running Graph Ablation..."

python -m src.experiments.run_ablation

echo "Done."
