#!/bin/bash
set -e

echo "Running Baselines and Overall KT Performance..."

python -m src.experiments.run_overall

echo "Done."
