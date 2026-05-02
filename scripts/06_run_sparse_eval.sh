#!/bin/bash
set -e

echo "Running Sparse Skill Evaluation..."

python -m src.experiments.run_sparse_skill

echo "Done."
