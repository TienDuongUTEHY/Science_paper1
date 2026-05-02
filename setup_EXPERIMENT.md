# setup_EXPERIMENT.md

## Project: scientific_paper1

**Paper title:** Leakage-Controlled Multi-Relation Skill Graph Construction for Knowledge Tracing  
**Main objective:** Build a reproducible experimental codebase for the first conference paper. The project must implement data preprocessing, leakage-controlled skill graph construction, graph variants, baseline Knowledge Tracing models, leakage analysis, sparse-skill evaluation, sensitivity analysis, and result table generation.

---

## 1. Research Goal

This project supports the paper:

> **Leakage-Controlled Multi-Relation Skill Graph Construction for Knowledge Tracing**

The core claim to test is:

> In graph-based Knowledge Tracing, evaluation results can be distorted if the skill graph is constructed using validation/test interactions. A train-only, leakage-controlled multi-relation skill graph provides a fairer and more reliable evaluation protocol. Multi-relation skill graphs may also improve prediction, especially for sparse skills.

The project focuses on **graph construction and evaluation protocol**, not on proposing a new KT backbone.

---

## 2. Required Experimental Questions

The codebase must support the following experimental questions:

| ID | Question |
|---|---|
| EQ1 | Does a multi-relation skill graph improve Knowledge Tracing compared with no graph? |
| EQ2 | Which relation contributes most: prerequisite, similarity, or co-occurrence? |
| EQ3 | Does graph construction using full data inflate performance compared with train-only graph construction? |
| EQ4 | Does the graph help more on sparse skills than frequent skills? |
| EQ5 | Are the results stable across datasets, random seeds, graph thresholds, and split strategies? |

---

## 3. Target Project Structure

Create the following project structure:

```text
scientific_paper1/
├── README.md
├── setup_EXPERIMENT.md
├── requirements.txt
├── environment.yml
├── configs/
│   ├── dataset_assist2012.yaml
│   ├── dataset_junyi.yaml
│   ├── dataset_kdd2010.yaml
│   ├── model_dkt.yaml
│   ├── model_simplekt.yaml
│   ├── model_gkt.yaml
│   ├── graph_default.yaml
│   └── experiment_matrix.yaml
├── data/
│   ├── raw/
│   │   ├── assist2012/
│   │   ├── junyi/
│   │   └── kdd2010/
│   ├── processed/
│   │   ├── assist2012/
│   │   ├── junyi/
│   │   └── kdd2010/
│   └── external/
├── graphs/
│   ├── assist2012/
│   ├── junyi/
│   └── kdd2010/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── preprocess.py
│   │   ├── split.py
│   │   ├── qmatrix.py
│   │   └── skill_stats.py
│   ├── graph/
│   │   ├── build_cooccurrence.py
│   │   ├── build_similarity.py
│   │   ├── build_prerequisite.py
│   │   ├── build_multirelation.py
│   │   ├── leakage_graphs.py
│   │   ├── graph_stats.py
│   │   └── cycle_removal.py
│   ├── models/
│   │   ├── dkt.py
│   │   ├── simplekt_wrapper.py
│   │   ├── gkt.py
│   │   └── graph_adapter.py
│   ├── training/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── metrics.py
│   │   ├── sparse_eval.py
│   │   └── seed.py
│   ├── experiments/
│   │   ├── run_overall.py
│   │   ├── run_ablation.py
│   │   ├── run_leakage.py
│   │   ├── run_sparse_skill.py
│   │   ├── run_sensitivity.py
│   │   └── run_robustness.py
│   └── utils/
│       ├── io.py
│       ├── logging.py
│       └── tables.py
├── scripts/
│   ├── 00_check_environment.sh
│   ├── 01_preprocess_all.sh
│   ├── 02_build_graphs.sh
│   ├── 03_run_baselines.sh
│   ├── 04_run_graph_ablation.sh
│   ├── 05_run_leakage_analysis.sh
│   ├── 06_run_sparse_eval.sh
│   ├── 07_run_sensitivity.sh
│   └── 08_make_tables.sh
├── notebooks/
│   ├── 01_dataset_statistics.ipynb
│   ├── 02_graph_statistics.ipynb
│   ├── 03_result_analysis.ipynb
│   └── 04_figures_for_paper.ipynb
├── results/
│   ├── logs/
│   ├── checkpoints/
│   ├── predictions/
│   ├── metrics/
│   ├── tables/
│   └── figures/
├── paper_assets/
│   ├── tables/
│   ├── figures/
│   └── latex_snippets/
└── tests/
    ├── test_no_leakage.py
    ├── test_graph_construction.py
    ├── test_sparse_eval.py
    └── test_metrics.py
```

---

## 4. Environment Requirements

Create both `requirements.txt` and `environment.yml`.

### 4.1. Python Version

Use:

```text
Python >= 3.9
```

### 4.2. Required Libraries

`requirements.txt` should include at least:

```text
numpy
pandas
scipy
scikit-learn
networkx
matplotlib
seaborn
tqdm
pyyaml
joblib
pytest
jupyter
notebook
ipykernel
torch
torchvision
torchaudio
torch-geometric
```

Optional but useful:

```text
wandb
tensorboard
pyarrow
fastparquet
```

If `pyKT` is available and compatible, add instructions in `README.md` for installing it. If integration is difficult, implement lightweight DKT/GKT baselines directly and leave simpleKT as optional.

---

## 5. Dataset Processing Requirements

The project must support at least:

| Dataset | Priority | Usage |
|---|---:|---|
| ASSISTments 2012 | Required | Main dataset |
| Junyi Academy | Required | Validation dataset, useful for prerequisite relation |
| KDD Cup 2010 | Optional but recommended | Robustness dataset |
| EdNet-KT1 subset | Not required for paper 1 | Reserve for later scalability paper |

### 5.1. Standard Interaction Format

All processed datasets must be converted to the same schema:

```text
student_id, question_id, skill_id, correct, timestamp
```

Required field definitions:

| Field | Type | Description |
|---|---|---|
| student_id | string/int | Unique learner identifier |
| question_id | string/int | Unique question/exercise identifier |
| skill_id | string/int | Knowledge component / skill identifier |
| correct | int | 1 for correct, 0 for incorrect |
| timestamp | int/float/datetime | Interaction order or time |

### 5.2. Multi-Skill Questions

If a question maps to multiple skills, support one of the following strategies via config:

```yaml
multi_skill_strategy: "explode"      # one row per skill
# or
multi_skill_strategy: "primary"      # keep only primary skill
# or
multi_skill_strategy: "multi_hot"    # keep list/multi-hot representation
```

For paper 1, default to:

```yaml
multi_skill_strategy: "explode"
```

Document this decision clearly in `README.md` and the generated dataset statistics.

### 5.3. Data Cleaning Rules

Implement:

1. Remove rows with missing `student_id`, `question_id`, `skill_id`, or `correct`.
2. Convert correctness to binary integer.
3. Sort interactions by `student_id` and `timestamp`.
4. Remove users with fewer than a configurable minimum number of interactions.
5. Remove skills with zero train interactions after splitting.
6. Save mapping files:

```text
student2id.json
question2id.json
skill2id.json
id2skill.json
```

---

## 6. Data Splitting Requirements

Splitting must happen **before** graph construction.

Implement two split strategies.

### 6.1. Learner-Based Split

Default split:

```yaml
split_strategy: "learner"
train_ratio: 0.70
valid_ratio: 0.10
test_ratio: 0.20
seed: 42
```

Requirement:

- A student must appear in only one of train, validation, or test.

### 6.2. Temporal Split

Alternative split:

```yaml
split_strategy: "temporal"
train_ratio: 0.70
valid_ratio: 0.10
test_ratio: 0.20
```

Requirement:

- Train contains earlier interactions.
- Validation contains middle interactions.
- Test contains later interactions.

### 6.3. Split Output Files

For each dataset and split strategy, save:

```text
data/processed/{dataset}/{split_strategy}/train.csv
data/processed/{dataset}/{split_strategy}/valid.csv
data/processed/{dataset}/{split_strategy}/test.csv
data/processed/{dataset}/{split_strategy}/q_matrix.csv
data/processed/{dataset}/{split_strategy}/skill_stats.csv
```

### 6.4. Leakage Unit Tests

Implement `tests/test_no_leakage.py` to verify:

1. Learner split has no overlapping students.
2. Temporal split respects timestamp order.
3. Graph construction functions do not read validation/test files when mode is `train_only`.

---

## 7. Skill Statistics Requirements

Create `src/data/skill_stats.py`.

For each dataset, compute:

| Statistic | Description |
|---|---|
| num_users | Number of students |
| num_questions | Number of questions |
| num_skills | Number of skills |
| num_interactions | Number of rows |
| interactions_per_skill | Count per skill |
| interactions_per_user | Count per user |
| user_skill_density | Non-zero user-skill pairs divided by all possible pairs |
| sparse_skills_50 | Skills with fewer than 50 train interactions |
| sparse_skills_100 | Skills with fewer than 100 train interactions |
| sparse_skills_200 | Skills with fewer than 200 train interactions |
| frequent_skills_500 | Skills with more than 500 train interactions |

Save:

```text
results/tables/dataset_statistics.csv
results/figures/{dataset}_interactions_per_skill.png
```

---

## 8. Graph Construction Requirements

All graph construction must follow the rule:

> Split first, construct graph second.

The default valid graph is:

```text
Train-only graph
```

No graph construction function may access validation/test interactions unless explicitly running leakage analysis.

---

## 9. Graph Types to Implement

Implement the following graph variants:

| ID | Graph Name | Edges Included |
|---|---|---|
| G0 | no_graph | none |
| G1 | pre_only | prerequisite |
| G2 | sim_only | similarity |
| G3 | co_only | co-occurrence |
| G4 | pre_sim | prerequisite + similarity |
| G5 | pre_co | prerequisite + co-occurrence |
| G6 | sim_co | similarity + co-occurrence |
| G7 | full | prerequisite + similarity + co-occurrence |

Each graph must be saved as an edge list:

```text
graphs/{dataset}/{split_strategy}/{graph_scope}/{graph_name}.csv
```

Required columns:

```text
src_skill_id, dst_skill_id, relation_type, weight, directed
```

Where:

```text
relation_type ∈ {pre, sim, co}
directed ∈ {0, 1}
```

---

## 10. Co-occurrence Edge Construction

Create `src/graph/build_cooccurrence.py`.

### 10.1. Definition

Two skills are connected if they co-occur in the same question, same session, or local sequence window.

Default mode:

```yaml
cooccurrence_mode: "same_question"
```

### 10.2. Weight Formula

Use normalized co-occurrence:

```text
w_ij = count(c_i, c_j) / sqrt(count(c_i) * count(c_j))
```

### 10.3. Thresholds

Support:

```yaml
theta_co: [0.05, 0.10, 0.20]
```

Default:

```yaml
theta_co: 0.10
```

### 10.4. Output

Co-occurrence edges are undirected:

```text
directed = 0
relation_type = co
```

---

## 11. Similarity Edge Construction

Create `src/graph/build_similarity.py`.

### 11.1. Recommended Naming

If no textual skill metadata is available, call this relation:

```text
interaction-based skill similarity
```

not semantic similarity.

### 11.2. Skill Vector Options

Support at least one of the following:

```yaml
skill_vector_mode: "question_distribution"
# optional:
skill_vector_mode: "student_performance_distribution"
skill_vector_mode: "node2vec"
```

Default:

```yaml
skill_vector_mode: "question_distribution"
```

### 11.3. Similarity Formula

Use cosine similarity:

```text
sim(c_i, c_j) = cosine(v_i, v_j)
```

Add edge if:

```text
sim(c_i, c_j) >= theta_sim
```

### 11.4. Thresholds

Support:

```yaml
theta_sim: [0.30, 0.50, 0.70]
```

Default:

```yaml
theta_sim: 0.50
```

### 11.5. Output

Similarity edges are undirected:

```text
directed = 0
relation_type = sim
```

---

## 12. Prerequisite Edge Construction

Create `src/graph/build_prerequisite.py`.

### 12.1. Ground-Truth Mode

If the dataset provides prerequisite relations, support:

```yaml
prerequisite_mode: "ground_truth"
```

Use this especially for Junyi if prerequisite metadata is available.

### 12.2. Inferred Candidate Mode

If no ground truth is available, support:

```yaml
prerequisite_mode: "inferred_candidate"
```

Important language for the paper:

> These edges are treated as inferred prerequisite candidates, not definitive pedagogical prerequisite relations.

### 12.3. Simple Inference Rule

A skill `c_i` is a candidate prerequisite of `c_j` if:

1. `c_i` frequently appears before `c_j` in the same learner sequence.
2. The directed dependency score exceeds a threshold.

A simple score:

```text
score(c_i -> c_j) = count(c_i before c_j) / count(c_i and c_j co-observed)
```

Add edge if:

```text
score(c_i -> c_j) >= theta_pre
```

### 12.4. Thresholds

Support:

```yaml
theta_pre: [0.05, 0.10, 0.20]
```

Default:

```yaml
theta_pre: 0.10
```

### 12.5. Cycle Removal

Prerequisite graph must be a DAG.

Create `src/graph/cycle_removal.py`.

Method:

1. Detect cycles using NetworkX.
2. In each cycle, remove the edge with the lowest weight.
3. Repeat until no cycle remains.

Prerequisite edges are directed:

```text
directed = 1
relation_type = pre
```

---

## 13. Multi-Relation Graph Builder

Create `src/graph/build_multirelation.py`.

This file should combine relation-specific edge lists into graph variants.

Function signature suggestion:

```python
def build_graph_variant(
    pre_edges: pd.DataFrame,
    sim_edges: pd.DataFrame,
    co_edges: pd.DataFrame,
    variant: str,
    output_path: str,
) -> pd.DataFrame:
    """Build graph variant from selected relation types."""
```

Supported variants:

```text
no_graph
pre_only
sim_only
co_only
pre_sim
pre_co
sim_co
full
```

---

## 14. Leakage Graph Construction

Create `src/graph/leakage_graphs.py`.

Support three graph scopes:

| Scope | Data Used | Valid for Final Evaluation? |
|---|---|---|
| train_only | train | Yes |
| train_val | train + validation | No, leakage analysis only |
| full_data | train + validation + test | No, leakage analysis only |

The project must clearly mark leaky graphs in filenames and result tables.

Example paths:

```text
graphs/assist2012/learner/train_only/full.csv
graphs/assist2012/learner/train_val/full.csv
graphs/assist2012/learner/full_data/full.csv
```

Important:

- `train_val` and `full_data` graphs are only for leakage analysis.
- Never use them as the main proposed method.

---

## 15. Graph Statistics

Create `src/graph/graph_stats.py`.

For every graph, compute:

| Metric | Description |
|---|---|
| num_nodes | Number of skills |
| num_edges | Number of edges |
| num_pre_edges | Number of prerequisite edges |
| num_sim_edges | Number of similarity edges |
| num_co_edges | Number of co-occurrence edges |
| average_degree | Mean degree |
| density | Graph density |
| num_isolated_nodes | Number of isolated skills |
| sparse_skill_avg_degree_50 | Average degree for skills with <50 train interactions |
| sparse_skill_avg_degree_100 | Average degree for skills with <100 train interactions |
| sparse_skill_avg_degree_200 | Average degree for skills with <200 train interactions |

Save:

```text
results/tables/graph_statistics.csv
```

---

## 16. Model Requirements

The project must support at least:

| Model | Priority | Purpose |
|---|---:|---|
| DKT | Required | Basic sequence KT baseline |
| simpleKT or AKT | Recommended | Strong sequence KT baseline |
| GKT or SKT | Required | Graph-based KT backbone |

### 16.1. Minimum Acceptable Implementation

If time is limited, implement:

1. DKT baseline.
2. GKT-style graph KT model.
3. Optional simpleKT wrapper if pyKT integration succeeds.

### 16.2. Model Input

All models must use the same train/valid/test split.

Graph-based models must accept:

```text
edge_index
edge_weight
relation_type
```

If the model cannot use multi-relation edges directly, implement a graph adapter that converts multi-relation graph into:

1. weighted adjacency matrix; or
2. relation-specific adjacency matrices; or
3. combined normalized adjacency.

Document the chosen strategy.

---

## 17. Training Requirements

Create `src/training/train.py`.

Support command-line arguments:

```bash
python -m src.training.train \
  --dataset assist2012 \
  --split learner \
  --model gkt \
  --graph full \
  --graph_scope train_only \
  --seed 42 \
  --config configs/model_gkt.yaml
```

### 17.1. Training Rules

1. Select best checkpoint by validation AUC.
2. Evaluate test only after validation selection.
3. Save predictions for later subgroup evaluation.
4. Use deterministic seed where possible.

### 17.2. Checkpoint Path

```text
results/checkpoints/{dataset}/{split}/{model}/{graph_scope}/{graph}/{seed}/best.pt
```

### 17.3. Prediction Path

```text
results/predictions/{dataset}/{split}/{model}/{graph_scope}/{graph}/{seed}/test_predictions.csv
```

Prediction file required columns:

```text
student_id, question_id, skill_id, y_true, y_prob, timestamp
```

---

## 18. Metrics Requirements

Create `src/training/metrics.py`.

Compute:

| Metric | Required |
|---|---:|
| AUC-ROC | Yes |
| Accuracy | Yes |
| RMSE | Yes |
| NLL / Binary cross entropy | Recommended |
| Brier score | Optional |
| ECE | Optional |

Save metric files:

```text
results/metrics/{dataset}_{split}_{model}_{graph_scope}_{graph}_{seed}.json
```

---

## 19. Sparse-Skill Evaluation

Create `src/training/sparse_eval.py`.

Sparse skills must be defined using **train interactions only**.

Supported groups:

| Group | Definition |
|---|---|
| sparse_50 | skills with <50 train interactions |
| sparse_100 | skills with <100 train interactions |
| sparse_200 | skills with <200 train interactions |
| frequent_500 | skills with >500 train interactions |

For each prediction file, compute:

```text
overall_auc
sparse_auc_50
sparse_auc_100
sparse_auc_200
frequent_auc_500
```

Save:

```text
results/tables/sparse_skill_results.csv
```

Important:

If a subgroup has too few positive/negative examples to compute AUC, return `NaN` and log a warning.

---

## 20. Experiment Groups to Implement

Implement scripts for the following experiment groups.

---

### Group A: Dataset Statistics

Script:

```bash
bash scripts/01_preprocess_all.sh
```

Outputs:

```text
results/tables/dataset_statistics.csv
results/figures/{dataset}_interactions_per_skill.png
```

Checklist:

- [ ] Count users.
- [ ] Count questions.
- [ ] Count skills.
- [ ] Count interactions.
- [ ] Count sparse skills at thresholds 50, 100, 200.
- [ ] Plot interaction distribution per skill.

---

### Group B: Graph Construction Statistics

Script:

```bash
bash scripts/02_build_graphs.sh
```

Outputs:

```text
results/tables/graph_statistics.csv
```

Checklist:

- [ ] Build pre-only graph.
- [ ] Build sim-only graph.
- [ ] Build co-only graph.
- [ ] Build full graph.
- [ ] Compute graph density.
- [ ] Compute isolated skills.
- [ ] Compute sparse-skill degree.

---

### Group C: Overall KT Performance

Script:

```bash
bash scripts/03_run_baselines.sh
```

Run models:

```text
DKT
simpleKT or AKT, if available
GKT or SKT
```

Run on graphs:

```text
no_graph
pre_only
sim_only
co_only
full
```

Use seeds:

```text
42, 123, 2025
```

Optional full seeds:

```text
42, 123, 2025, 3407, 777
```

Output:

```text
results/tables/overall_performance.csv
```

---

### Group D: Relation Ablation

Script:

```bash
bash scripts/04_run_graph_ablation.sh
```

Run graph variants:

```text
no_graph
pre_only
sim_only
co_only
pre_sim
pre_co
sim_co
full
```

Output:

```text
results/tables/relation_ablation.csv
```

Required table columns:

```text
dataset, split, model, graph, seed, auc, accuracy, rmse, nll
```

---

### Group E: Leakage Analysis

Script:

```bash
bash scripts/05_run_leakage_analysis.sh
```

Run graph scopes:

```text
train_only
train_val
full_data
```

Use graph:

```text
full
```

Output:

```text
results/tables/leakage_analysis.csv
```

Required columns:

```text
dataset, split, model, graph_scope, seed, auc, sparse_auc_100, delta_auc_vs_train_only, delta_sparse_auc_vs_train_only
```

Important interpretation:

- `full_data` may achieve higher scores.
- Do not call it better.
- Mark it as invalid for fair test evaluation.

---

### Group F: Sparse-Skill Evaluation

Script:

```bash
bash scripts/06_run_sparse_eval.sh
```

Output:

```text
results/tables/sparse_skill_results.csv
```

Required columns:

```text
dataset, split, model, graph_scope, graph, seed, overall_auc, sparse_auc_50, sparse_auc_100, sparse_auc_200, frequent_auc_500
```

---

### Group G: Threshold Sensitivity

Script:

```bash
bash scripts/07_run_sensitivity.sh
```

Vary:

```text
theta_co ∈ {0.05, 0.10, 0.20}
theta_sim ∈ {0.30, 0.50, 0.70}
theta_pre ∈ {0.05, 0.10, 0.20}
top_k ∈ {3, 5, 10}
```

Do not run full grid unless efficient. Recommended:

1. Fix two thresholds and vary one.
2. Select thresholds using validation AUC only.
3. Report test result once after selection.

Output:

```text
results/tables/threshold_sensitivity.csv
results/figures/threshold_sensitivity_auc.png
```

---

### Group H: Robustness to Noisy Edges

Optional.

Script:

```bash
python -m src.experiments.run_robustness
```

Noise settings:

```text
add_random_edges: 5%, 10%, 20%
remove_edges: 10%
```

Output:

```text
results/tables/noisy_edge_robustness.csv
```

---

### Group I: Runtime and Complexity

Script:

```bash
python -m src.experiments.run_runtime
```

Track:

```text
graph_build_time_sec
train_time_per_epoch_sec
total_train_time_sec
peak_gpu_memory_gb
num_edges
```

Output:

```text
results/tables/runtime_complexity.csv
```

---

## 21. Minimum Experiment Matrix for Conference Submission

If time is limited, run this minimum matrix:

| Component | Minimum Requirement |
|---|---|
| Datasets | ASSISTments 2012 + Junyi |
| Splits | Learner-based split |
| Models | DKT + GKT/SKT |
| Graphs | no_graph, pre_only, sim_only, co_only, full |
| Leakage scopes | train_only, full_data |
| Sparse groups | sparse_100, sparse_200 |
| Seeds | 3 seeds |
| Metrics | AUC, Accuracy, RMSE, Sparse AUC |

This is enough for a first conference paper if the analysis is clear.

---

## 22. Recommended Full Experiment Matrix

For a stronger paper, run:

| Component | Recommended Requirement |
|---|---|
| Datasets | ASSISTments 2012 + Junyi + KDD Cup 2010 |
| Splits | Learner-based + temporal |
| Models | DKT + simpleKT/AKT + GKT/SKT |
| Graphs | no_graph, pre_only, sim_only, co_only, pre_sim, pre_co, sim_co, full |
| Leakage scopes | train_only, train_val, full_data |
| Sparse groups | sparse_50, sparse_100, sparse_200, frequent_500 |
| Seeds | 5 seeds |
| Extra analysis | threshold sensitivity + optional noisy-edge robustness |

---

## 23. Result Tables for the Paper

The project must generate paper-ready CSV and LaTeX tables.

### Table 1: Dataset Statistics

Output:

```text
paper_assets/tables/table1_dataset_statistics.tex
```

Columns:

```text
Dataset, Users, Questions, Skills, Interactions, Sparse@100 Skills, Density
```

### Table 2: Graph Statistics

Output:

```text
paper_assets/tables/table2_graph_statistics.tex
```

Columns:

```text
Dataset, Graph, Nodes, Edges, Pre, Sim, Co, Avg Degree, Isolated Skills
```

### Table 3: Overall KT Performance

Output:

```text
paper_assets/tables/table3_overall_performance.tex
```

Columns:

```text
Dataset, Model, Graph, AUC, Accuracy, RMSE
```

Report:

```text
mean ± std
```

### Table 4: Relation Ablation

Output:

```text
paper_assets/tables/table4_relation_ablation.tex
```

Columns:

```text
Dataset, No Graph, Pre, Sim, Co, Pre+Sim, Pre+Co, Sim+Co, Full
```

### Table 5: Leakage Impact

Output:

```text
paper_assets/tables/table5_leakage_impact.tex
```

Columns:

```text
Dataset, Train-only AUC, Train+Val AUC, Full-data AUC, ΔAUC Leakage
```

### Table 6: Sparse-Skill AUC

Output:

```text
paper_assets/tables/table6_sparse_skill_auc.tex
```

Columns:

```text
Dataset, Model/Graph, Overall AUC, Sparse@50, Sparse@100, Sparse@200, Frequent@500
```

---

## 24. Required Figures for the Paper

Generate:

### Figure 1: Graph Construction Pipeline

Path:

```text
paper_assets/figures/fig1_pipeline.png
```

Content:

```text
Raw Dataset → Split → Train-only Graph Construction → Graph Variants → KT Model → Evaluation
```

### Figure 2: Interactions Per Skill

Path:

```text
paper_assets/figures/fig2_interactions_per_skill.png
```

Content:

- Histogram or log-scale bar chart.
- Show sparse-skill threshold lines at 50, 100, 200.

### Figure 3: Skill Graph Visualization

Path:

```text
paper_assets/figures/fig3_skill_graph_visualization.png
```

Content:

- Small sampled graph.
- Different edge styles or colors for pre, sim, and co.

### Figure 4: Leakage AUC Gap

Path:

```text
paper_assets/figures/fig4_leakage_auc_gap.png
```

Content:

- Bar chart: train-only vs full-data graph.
- Show ΔAUC.

### Figure 5: Threshold Sensitivity

Path:

```text
paper_assets/figures/fig5_threshold_sensitivity.png
```

Content:

- Line plot: threshold vs validation AUC / graph density.

---

## 25. Statistical Reporting

For each main result:

1. Run at least 3 seeds.
2. Report mean ± standard deviation.
3. Optional: paired t-test or Wilcoxon signed-rank test between no_graph and full graph.
4. Optional: report confidence interval.

Create:

```text
src/training/stat_tests.py
```

Support:

```text
paired_t_test
wilcoxon_signed_rank
```

---

## 26. Logging and Reproducibility

Every run must save a JSON config snapshot:

```text
results/logs/{run_id}/config.json
results/logs/{run_id}/metrics.json
results/logs/{run_id}/stdout.log
```

Run ID format:

```text
{dataset}_{split}_{model}_{graph_scope}_{graph}_seed{seed}
```

Example:

```text
assist2012_learner_gkt_train_only_full_seed42
```

Set seeds for:

```python
random
numpy
torch
torch.cuda
```

---

## 27. Command-Line Interface

The following commands should work.

### 27.1. Check Environment

```bash
bash scripts/00_check_environment.sh
```

### 27.2. Preprocess All Datasets

```bash
bash scripts/01_preprocess_all.sh
```

### 27.3. Build Graphs

```bash
bash scripts/02_build_graphs.sh
```

### 27.4. Run Baselines

```bash
bash scripts/03_run_baselines.sh
```

### 27.5. Run Graph Ablation

```bash
bash scripts/04_run_graph_ablation.sh
```

### 27.6. Run Leakage Analysis

```bash
bash scripts/05_run_leakage_analysis.sh
```

### 27.7. Run Sparse Evaluation

```bash
bash scripts/06_run_sparse_eval.sh
```

### 27.8. Run Sensitivity Analysis

```bash
bash scripts/07_run_sensitivity.sh
```

### 27.9. Generate Tables

```bash
bash scripts/08_make_tables.sh
```

---

## 28. Testing Requirements

Implement tests:

### 28.1. No Leakage Test

File:

```text
tests/test_no_leakage.py
```

Test:

- Graph builder in `train_only` mode only reads train file.
- No validation/test file is loaded.
- Learner split has disjoint users.

### 28.2. Graph Construction Test

File:

```text
tests/test_graph_construction.py
```

Test:

- Edge list has required columns.
- Edge weights are within valid range.
- Directed field is correct.
- Prerequisite graph is acyclic after cycle removal.

### 28.3. Sparse Evaluation Test

File:

```text
tests/test_sparse_eval.py
```

Test:

- Sparse skills are computed from train interactions only.
- AUC is NaN if only one class exists in subgroup.

### 28.4. Metrics Test

File:

```text
tests/test_metrics.py
```

Test:

- AUC, accuracy, RMSE, and NLL match sklearn or expected values.

Run:

```bash
pytest tests/
```

---

## 29. README.md Requirements

Create a clear `README.md` with:

1. Project overview.
2. Paper title.
3. Experimental goal.
4. Installation instructions.
5. Dataset download instructions.
6. Data preprocessing command.
7. Graph construction command.
8. Training command.
9. Evaluation command.
10. Result table generation command.
11. Explanation of leakage-controlled graph construction.
12. Warning that full-data graph is only for leakage analysis.
13. Citation placeholders.

---

## 30. Important Scientific Constraints

Follow these constraints strictly:

1. Do not construct the main graph from full data.
2. Do not tune thresholds on the test set.
3. Do not report `full_data` graph as the proposed method.
4. Do not call inferred prerequisite edges true prerequisites unless ground truth exists.
5. Always define sparse skills using train interactions only.
6. Always report mean ± standard deviation across seeds.
7. Save all configs and random seeds.
8. Keep the code modular so the second paper can add SSA-CL later.

---

## 31. Future Extension Hooks

Design the project so it can later support:

1. Structure-Aware Contrastive Learning.
2. Frequency-aware node masking.
3. Selective auxiliary edge dropping.
4. Pretrain-then-finetune training.
5. Joint KT + SSL training.
6. Knowledge distillation.

Add placeholder folders:

```text
src/ssl/
src/distillation/
```

Do not implement them for paper 1 unless explicitly requested.

---

## 32. Definition of Done

The project is complete for paper 1 when the following files exist:

```text
results/tables/dataset_statistics.csv
results/tables/graph_statistics.csv
results/tables/overall_performance.csv
results/tables/relation_ablation.csv
results/tables/leakage_analysis.csv
results/tables/sparse_skill_results.csv
paper_assets/tables/table1_dataset_statistics.tex
paper_assets/tables/table2_graph_statistics.tex
paper_assets/tables/table3_overall_performance.tex
paper_assets/tables/table4_relation_ablation.tex
paper_assets/tables/table5_leakage_impact.tex
paper_assets/tables/table6_sparse_skill_auc.tex
paper_assets/figures/fig1_pipeline.png
paper_assets/figures/fig2_interactions_per_skill.png
paper_assets/figures/fig4_leakage_auc_gap.png
```

And these commands run without error:

```bash
bash scripts/00_check_environment.sh
bash scripts/01_preprocess_all.sh
bash scripts/02_build_graphs.sh
bash scripts/03_run_baselines.sh
bash scripts/04_run_graph_ablation.sh
bash scripts/05_run_leakage_analysis.sh
bash scripts/06_run_sparse_eval.sh
bash scripts/08_make_tables.sh
pytest tests/
```

---

## 33. Suggested First Implementation Order for Antigravity

Implement in this order:

1. Create project folders.
2. Create `requirements.txt`, `environment.yml`, and `README.md`.
3. Implement data preprocessing and splitting.
4. Implement skill statistics.
5. Implement co-occurrence graph first.
6. Implement similarity graph second.
7. Implement prerequisite candidate graph third.
8. Implement graph variants.
9. Implement graph statistics.
10. Implement DKT baseline.
11. Implement GKT-style graph model.
12. Implement training and evaluation scripts.
13. Implement sparse-skill evaluation.
14. Implement leakage analysis.
15. Implement table generation.
16. Implement tests.
17. Generate paper-ready outputs.

---

## 34. Short Prompt for Antigravity

Use this as the project instruction:

```text
Build a reproducible Python research codebase named scientific_paper1 for the paper "Leakage-Controlled Multi-Relation Skill Graph Construction for Knowledge Tracing". The codebase must preprocess KT datasets, split data before graph construction, build train-only multi-relation skill graphs with prerequisite, similarity, and co-occurrence relations, create graph variants, train KT baselines including DKT and GKT/SKT-style models, evaluate AUC/Accuracy/RMSE, compute sparse-skill AUC using train-defined sparse skills, compare train-only vs full-data leaky graph construction, run ablations across graph relation types, and generate paper-ready CSV/LaTeX tables and figures. Ensure all experiments are reproducible across seeds and include tests that prevent data leakage.
```
