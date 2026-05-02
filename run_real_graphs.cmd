call d:\scientific_paper1\miniconda3\Scripts\activate.bat scientific_paper1
python -m src.graph.leakage_graphs --dataset_config configs/dataset_assist2012.yaml --graph_config configs/graph_default.yaml
python -m src.graph.graph_stats
