#!/bin/bash
set -e

echo "Generating Paper Tables..."

# We could create a python script that reads the CSVs from results/tables
# and outputs them using src.utils.tables.create_latex_table
# For brevity, creating a small inline python script.

python -c "
import pandas as pd
from pathlib import Path
from src.utils.tables import create_latex_table

out_dir = Path('paper_assets/tables')
out_dir.mkdir(parents=True, exist_ok=True)

in_dir = Path('results/tables')

files = [
    ('dataset_statistics.csv', 'table1_dataset_statistics.tex'),
    ('graph_statistics.csv', 'table2_graph_statistics.tex'),
    ('overall_performance.csv', 'table3_overall_performance.tex'),
    ('relation_ablation.csv', 'table4_relation_ablation.tex'),
    ('leakage_analysis.csv', 'table5_leakage_impact.tex'),
    ('sparse_skill_results.csv', 'table6_sparse_skill_auc.tex')
]

for csv_file, tex_file in files:
    if (in_dir / csv_file).exists():
        df = pd.read_csv(in_dir / csv_file)
        create_latex_table(df, out_dir / tex_file)
        print(f'Generated {tex_file}')
"

echo "Done."
