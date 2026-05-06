import pandas as pd
import numpy as np
from pathlib import Path

df = pd.read_csv('results/tables/overall_performance.csv')

# Filter per-seed splits only
df_seed = df[df['Split'].str.contains('learner_seed', na=False)].copy()

agg = (
    df_seed.groupby(['Dataset','Model','Graph'])
    .agg(
        AUC_mean=('AUC','mean'), AUC_std=('AUC','std'),
        ACC_mean=('Accuracy','mean'), ACC_std=('Accuracy','std'),
        RMSE_mean=('RMSE','mean'), RMSE_std=('RMSE','std')
    ).reset_index()
)
agg['AUC_str']  = agg.apply(lambda r: f"{r.AUC_mean:.4f}+/-{r.AUC_std:.4f}", axis=1)
agg['ACC_str']  = agg.apply(lambda r: f"{r.ACC_mean:.4f}+/-{r.ACC_std:.4f}", axis=1)
agg['RMSE_str'] = agg.apply(lambda r: f"{r.RMSE_mean:.4f}+/-{r.RMSE_std:.4f}", axis=1)

print("=== OVERALL PERFORMANCE (mean +/- std, seeds 42/43/44) ===\n")
for ds in ['assist2012','junyi']:
    print(f"--- {ds.upper()} ---")
    sub = agg[agg.Dataset==ds][['Model','Graph','AUC_str','ACC_str','RMSE_str']]
    sub.columns = ['Model','Graph','AUC','Accuracy','RMSE']
    print(sub.to_string(index=False))
    print()

print("=== DKT vs BEST GKT (mean AUC) ===")
for ds in ['assist2012','junyi']:
    dkt_auc  = agg[(agg.Dataset==ds)&(agg.Model=='dkt')]['AUC_mean'].values[0]
    gkt_best = agg[(agg.Dataset==ds)&(agg.Model=='gkt')].nlargest(1,'AUC_mean')
    best_auc   = gkt_best['AUC_mean'].values[0]
    best_graph = gkt_best['Graph'].values[0]
    delta = best_auc - dkt_auc
    print(f"  {ds:12s}: DKT={dkt_auc:.4f}  Best_GKT={best_auc:.4f} [{best_graph}]  delta={delta:+.4f}")

print("\n=== LEAKAGE ANALYSIS ===")
ldf = pd.read_csv('results/tables/leakage_analysis.csv')
if not ldf.empty:
    print(ldf[['dataset','graph_scope','auc']].to_string(index=False))
