#!/bin/bash
set -e

echo "Running Sensitivity Analysis..."

python -m src.experiments.run_sensitivity

echo "Done."
