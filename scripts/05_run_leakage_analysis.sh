#!/bin/bash
set -e

echo "Running Leakage Analysis..."

python -m src.experiments.run_leakage

echo "Done."
