call d:\scientific_paper1\miniconda3\Scripts\activate.bat scientific_paper1
python -m src.data.preprocess --config configs/dataset_dummy.yaml
python -m src.data.split --config configs/dataset_dummy.yaml
python -m src.data.skill_stats --config configs/dataset_dummy.yaml
