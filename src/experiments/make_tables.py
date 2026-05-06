"""
src/experiments/make_tables.py
Generate LaTeX tables for paper from results/tables/*.csv
"""
import pandas as pd
from pathlib import Path
from src.utils.tables import create_latex_table, format_mean_std


def make_tables():
    in_dir  = Path("results/tables")
    out_dir = Path("paper_assets/tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Table 1: Dataset statistics ---
    f = in_dir / "dataset_statistics.csv"
    if f.exists():
        create_latex_table(pd.read_csv(f), out_dir / "table1_dataset_statistics.tex")
        print("Generated table1_dataset_statistics.tex")

    # --- Table 2: Graph statistics (train_only only) ---
    f = in_dir / "graph_statistics.csv"
    if f.exists():
        df = pd.read_csv(f)
        df_to = df[df["Scope"] == "train_only"] if "Scope" in df.columns else df
        create_latex_table(df_to, out_dir / "table2_graph_statistics.tex")
        print("Generated table2_graph_statistics.tex")

    # --- Table 3: Overall performance (mean ± std across seeds) ---
    f = in_dir / "overall_performance.csv"
    if f.exists():
        df = pd.read_csv(f)
        if "Seed" in df.columns:
            agg = (
                df.groupby(["Dataset", "Model", "Graph"])
                .agg(
                    AUC_mean=("AUC", "mean"),
                    AUC_std=("AUC", "std"),
                    ACC_mean=("Accuracy", "mean"),
                    ACC_std=("Accuracy", "std"),
                    RMSE_mean=("RMSE", "mean"),
                    RMSE_std=("RMSE", "std"),
                )
                .reset_index()
            )
            agg["AUC"]      = [format_mean_std(m, s) for m, s in zip(agg.AUC_mean,  agg.AUC_std)]
            agg["Accuracy"] = [format_mean_std(m, s) for m, s in zip(agg.ACC_mean,  agg.ACC_std)]
            agg["RMSE"]     = [format_mean_std(m, s) for m, s in zip(agg.RMSE_mean, agg.RMSE_std)]
            final = agg[["Dataset", "Model", "Graph", "AUC", "Accuracy", "RMSE"]]
        else:
            final = df
        create_latex_table(final, out_dir / "table3_overall_performance.tex")
        print("Generated table3_overall_performance.tex")

    # --- Table 4: Relation ablation ---
    f = in_dir / "relation_ablation.csv"
    if f.exists():
        df = pd.read_csv(f)
        if "seed" in df.columns:
            agg = (
                df.groupby(["dataset", "model", "graph"])
                .agg(AUC_mean=("auc", "mean"), AUC_std=("auc", "std"))
                .reset_index()
            )
            agg["AUC"] = [format_mean_std(m, s) for m, s in zip(agg.AUC_mean, agg.AUC_std)]
            final = agg[["dataset", "model", "graph", "AUC"]]
        else:
            final = df
        create_latex_table(final, out_dir / "table4_relation_ablation.tex")
        print("Generated table4_relation_ablation.tex")

    # --- Table 5: Leakage analysis ---
    f = in_dir / "leakage_analysis.csv"
    if f.exists():
        df = pd.read_csv(f)
        if "seed" in df.columns:
            agg = (
                df.groupby(["dataset", "graph_scope"])
                .agg(AUC_mean=("auc", "mean"), AUC_std=("auc", "std"))
                .reset_index()
            )
            agg["AUC"] = [format_mean_std(m, s) for m, s in zip(agg.AUC_mean, agg.AUC_std)]
            # Delta vs train_only
            base = agg[agg["graph_scope"] == "train_only"][["dataset", "AUC_mean"]].rename(
                columns={"AUC_mean": "base_auc"}
            )
            agg = agg.merge(base, on="dataset", how="left")
            agg["Delta_AUC"] = (agg["AUC_mean"] - agg["base_auc"]).map(lambda x: f"{x:+.4f}")
            final = agg[["dataset", "graph_scope", "AUC", "Delta_AUC"]]
        else:
            final = df
        create_latex_table(final, out_dir / "table5_leakage_impact.tex")
        print("Generated table5_leakage_impact.tex")

    # --- Table 6: Sparse skill AUC ---
    f = in_dir / "sparse_skill_results.csv"
    if f.exists():
        df = pd.read_csv(f)
        create_latex_table(df, out_dir / "table6_sparse_skill_auc.tex")
        print("Generated table6_sparse_skill_auc.tex")

    print(f"\nAll tables saved to: {out_dir}/")


if __name__ == "__main__":
    make_tables()
