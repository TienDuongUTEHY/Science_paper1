call d:\scientific_paper1\miniconda3\Scripts\activate.bat scientific_paper1
python -m src.training.train --dataset dummy --model dkt --graph no_graph --graph_scope train_only --seed 42 --config configs/model_dkt.yaml
python -m src.training.train --dataset dummy --model gkt --graph full --graph_scope train_only --seed 42 --config configs/model_gkt.yaml
