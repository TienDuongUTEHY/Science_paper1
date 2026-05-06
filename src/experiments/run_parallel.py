"""
src/experiments/run_parallel.py
================================
Run experiments in parallel (N_JOBS concurrent subprocesses).
Each subprocess trains one model on GPU simultaneously.

RTX 3090 (25.8 GB VRAM) can comfortably run 2 GKT jobs in parallel.
"""
import sys
import json
import time
import yaml
import threading
import subprocess
import pandas as pd
from pathlib import Path
from queue import Queue


# ── Config ────────────────────────────────────────────────
N_JOBS = 1          # Set to 1 to avoid deadlocks for remaining runs
POLL   = 5          # seconds between status polls


def build_job_list(matrix: dict, mode: str = "overall") -> list[dict]:
    """Build list of all experiments to run."""
    datasets       = matrix.get("datasets", ["assist2012", "junyi"])
    seeds          = matrix.get("seeds", [42, 43, 44])
    split_template = matrix.get("split_template", "learner_seed{seed}")
    scope          = "train_only"

    if mode == "overall":
        models = matrix.get("models", ["dkt", "gkt"])
        graphs = matrix.get("graphs", ["no_graph", "pre_only", "co_only", "full"])
        scopes = ["train_only"]
    elif mode == "ablation":
        models = ["gkt"]
        graphs = matrix.get("ablations", ["no_graph", "pre_only", "sim_only", "co_only",
                                           "pre_sim", "pre_co", "sim_co", "full"])
        scopes = ["train_only"]
    elif mode == "leakage":
        models = ["gkt"]
        graphs = ["full"]
        scopes = ["train_val", "full_data"] # train_only is usually done in overall
    else:
        raise ValueError(f"Unknown mode: {mode}")

    jobs = []
    for dataset in datasets:
        for seed in seeds:
            split = split_template.format(seed=seed)
            split_dir = Path("data/processed") / dataset / split
            if not split_dir.exists():
                print(f"  [SKIP] {split_dir} not found")
                continue
            for model in models:
                graph_list = graphs if model == "gkt" else ["no_graph"]
                for graph in graph_list:
                    for scope in scopes:
                        run_id = f"{dataset}_{split}_{model}_{scope}_{graph}_seed{seed}"
                        mfile  = Path(f"results/metrics/{run_id}.json")
                        if mfile.exists():
                            continue  # already cached
                        jobs.append({
                            "run_id":  run_id,
                            "dataset": dataset,
                            "split":   split,
                            "model":   model,
                            "graph":   graph,
                            "scope":   scope,
                            "seed":    seed,
                            "config":  f"configs/model_{model}.yaml",
                        })
    return jobs


def worker(job_queue: Queue, results: list, lock: threading.Lock):
    """Worker thread: pull jobs from queue and run them one at a time."""
    while True:
        try:
            job = job_queue.get(timeout=3)
        except Exception:
            break

        cmd = [
            sys.executable, "-m", "src.training.train",
            "--dataset",     job["dataset"],
            "--split",       job["split"],
            "--model",       job["model"],
            "--graph",       job["graph"],
            "--graph_scope", job["scope"],
            "--seed",        str(job["seed"]),
            "--config",      job["config"],
        ]

        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=False, check=False)
        elapsed = time.time() - t0

        mfile = Path(f"results/metrics/{job['run_id']}.json")
        auc   = None
        if mfile.exists():
            with open(mfile) as f:
                auc = json.load(f).get("auc")

        with lock:
            results.append({**job, "auc": auc, "elapsed_s": round(elapsed)})
            done = len(results)
            status = f"AUC={auc:.4f}" if auc else "FAILED"
            print(f"  [{done}] {job['run_id']}  {status}  ({elapsed/60:.1f}min)")

        job_queue.task_done()


def run_parallel(mode: str = "overall"):
    with open("configs/experiment_matrix.yaml") as f:
        matrix = yaml.safe_load(f)

    jobs = build_job_list(matrix, mode)
    total = len(jobs)

    if total == 0:
        print("All experiments already cached. Nothing to run.")
        return

    print(f"\nParallel runner: {total} jobs, {N_JOBS} concurrent workers")
    print(f"GPU batch_size=1024, AMP=ON\n")

    q       = Queue()
    results = []
    lock    = threading.Lock()

    for job in jobs:
        q.put(job)

    threads = []
    for _ in range(N_JOBS):
        t = threading.Thread(target=worker, args=(q, results, lock), daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    # ── Aggregate results ──────────────────────────────────
    print(f"\n=== All {len(results)}/{total} jobs done ===")
    if results:
        df = pd.DataFrame(results)
        out = Path("results/tables")
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "overall_performance_parallel.csv", index=False)

        agg = (
            df[df.auc.notna()]
            .groupby(["dataset", "model", "graph"])
            .agg(AUC_mean=("auc", "mean"), AUC_std=("auc", "std"))
            .reset_index()
        )
        print(agg.to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="overall",
                        choices=["overall", "ablation", "leakage"])
    args = parser.parse_args()
    run_parallel(args.mode)
