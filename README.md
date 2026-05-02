# Leakage-Controlled Multi-Relation Skill Graph Construction for Knowledge Tracing

## Project Goal
This project provides a reproducible experimental codebase for the paper "Leakage-Controlled Multi-Relation Skill Graph Construction for Knowledge Tracing". The goal is to build data preprocessing, leakage-controlled skill graph construction, graph variants, baseline Knowledge Tracing models, and evaluation pipelines to test the impact of skill graph construction on validation/test interactions.

## Installation
1. Ensure Python 3.9+ is installed.
2. Install dependencies using conda or pip:

### Using Conda
```bash
conda env create -f environment.yml
conda activate scientific_paper1
```

### Using Pip
```bash
pip install -r requirements.txt
```

*(Note: If `pyKT` is required, install it according to its official instructions: `pip install pykt-toolkit`.)*

## Datasets
Place raw datasets in the `data/raw/` directory:
- `data/raw/assist2012/`
- `data/raw/junyi/`
- `data/raw/kdd2010/`

*Multi-skill questions strategy:* By default, multi-skill questions are handled by "explode", meaning one row per skill. This ensures that every skill is accounted for during interactions.

## Execution
Run the following scripts in sequence to replicate the experiments:

1. **Check Environment:**
```bash
bash scripts/00_check_environment.sh
```

2. **Preprocess Datasets:**
```bash
bash scripts/01_preprocess_all.sh
```

3. **Build Graphs:**
```bash
bash scripts/02_build_graphs.sh
```
*(Note: Full-data graphs are ONLY used for leakage analysis and are not valid for final test evaluation).*

4. **Run Baselines:**
```bash
bash scripts/03_run_baselines.sh
```

5. **Generate Tables:**
```bash
bash scripts/08_make_tables.sh
```

## Citation
*(Placeholder for citation)*
