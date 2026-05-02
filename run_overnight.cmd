@echo off
echo ====================================================
echo BẮT ĐẦU CHẠY THỰC NGHIỆM TỰ ĐỘNG QUA ĐÊM (ASSISTments 2012)
echo ====================================================

call d:\scientific_paper1\miniconda3\Scripts\activate.bat scientific_paper1

echo.
echo [1/5] Running Graph Ablation...
python -m src.experiments.run_ablation

echo.
echo [2/5] Running Leakage Analysis...
python -m src.experiments.run_leakage

echo.
echo [3/5] Running Sparse Skill Evaluation...
python -m src.experiments.run_sparse_skill

echo.
echo [4/5] Running Sensitivity Analysis...
python -m src.experiments.run_sensitivity

echo.
echo [5/5] Generating LaTeX Tables...
python -c "import pandas as pd; from pathlib import Path; from src.utils.tables import create_latex_table; out_dir = Path('paper_assets/tables'); out_dir.mkdir(parents=True, exist_ok=True); in_dir = Path('results/tables'); files = [('dataset_statistics.csv', 'table1_dataset_statistics.tex'), ('graph_statistics.csv', 'table2_graph_statistics.tex'), ('overall_performance.csv', 'table3_overall_performance.tex'), ('relation_ablation.csv', 'table4_relation_ablation.tex'), ('leakage_analysis.csv', 'table5_leakage_impact.tex'), ('sparse_skill_results.csv', 'table6_sparse_skill_auc.tex')]; [create_latex_table(pd.read_csv(in_dir / c), out_dir / t) for c, t in files if (in_dir / c).exists()]"

echo.
echo ====================================================
echo HOÀN THÀNH TẤT CẢ THỰC NGHIỆM! 
echo CÁC BẢNG KẾT QUẢ ĐÃ ĐƯỢC XUẤT RA TẠI paper_assets\tables\
echo ====================================================
