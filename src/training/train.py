import argparse
import yaml
import os
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import json

from src.models.dkt import DKT
from src.models.gkt import GKT
from src.models.graph_adapter import load_graph
from src.training.seed import set_seed
from src.training.metrics import compute_metrics, save_metrics

class KTDataset(Dataset):
    def __init__(self, df, max_seq_len=200):
        # group by student
        self.max_seq_len = max_seq_len
        self.data = []
        for user, group in df.groupby("student_id"):
            q = group["skill_id"].values # For KT, predicting skill. Question id is secondary.
            r = group["correct"].values
            # Split into chunks of max_seq_len
            for i in range(0, len(q), max_seq_len):
                q_chunk = q[i:i+max_seq_len]
                r_chunk = r[i:i+max_seq_len]
                self.data.append((q_chunk, r_chunk))
                
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        q_chunk, r_chunk = self.data[idx]
        seq_len = len(q_chunk)
        
        q = np.zeros(self.max_seq_len, dtype=np.int64)
        r = np.zeros(self.max_seq_len, dtype=np.int64)
        mask = np.zeros(self.max_seq_len, dtype=np.int64)
        
        q[:seq_len] = q_chunk
        r[:seq_len] = r_chunk
        mask[:seq_len] = 1
        
        return torch.tensor(q), torch.tensor(r), torch.tensor(mask), seq_len

def train_model():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="learner")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--graph", type=str, default="no_graph")
    parser.add_argument("--graph_scope", type=str, default="train_only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    set_seed(args.seed)

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # ── Load data (Parquet preferred, CSV fallback) ──────────────────────
    data_dir = Path("data/processed") / args.dataset / args.split

    def load_split(name):
        pq = data_dir / f"{name}.parquet"
        csv = data_dir / f"{name}.csv"
        if pq.exists():
            df = pd.read_parquet(pq)
        else:
            df = pd.read_csv(csv)
        # Ensure correct dtypes
        df["skill_id"]    = df["skill_id"].astype("int64")
        df["student_id"]  = df["student_id"].astype("int64")
        df["correct"]     = df["correct"].astype("int64")
        return df

    train_df = load_split("train")
    valid_df = load_split("valid")
    test_df  = load_split("test")

    # ── num_skills from metadata if available ────────────────────────────
    meta_path = data_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        num_skills = meta["num_skills"]
        print(f"  num_skills from metadata: {num_skills}")
    else:
        num_skills = int(max(
            train_df["skill_id"].max(),
            valid_df["skill_id"].max(),
            test_df["skill_id"].max()
        ) + 1)
        print(f"  num_skills computed: {num_skills}")

    train_dataset = KTDataset(train_df)
    valid_dataset = KTDataset(valid_df)
    test_dataset = KTDataset(test_df)
    
    batch_size = config.get("batch_size", 64)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Load Graph
    if args.model == "gkt" and args.graph != "no_graph":
        graph_path = Path("graphs") / args.dataset / args.split / args.graph_scope / f"{args.graph}.csv"
        edge_index, edge_weight = load_graph(graph_path, num_skills)
    else:
        edge_index, edge_weight = None, None
        
    # Init Model
    if args.model == "dkt":
        model = DKT(num_skills=num_skills, embed_dim=config.get("embed_dim", 128), hidden_dim=config.get("hidden_dim", 128))
    elif args.model == "gkt":
        model = GKT(num_skills=num_skills, embed_dim=config.get("embed_dim", 128), hidden_dim=config.get("hidden_dim", 128))
    else:
        raise ValueError(f"Unknown model: {args.model}")
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # Enable cuDNN auto-tuner for fixed-size inputs
    if device.type == "cuda":
        cudnn.benchmark = True

    # Scale batch size for GPU (larger = better GPU util)
    gpu_batch = config.get("batch_size_gpu", 1024) if device.type == "cuda" else config.get("batch_size", 64)
    batch_size = gpu_batch

    num_workers = 0  # Windows requires 0 for DataLoader workers
    pin = device.type == "cuda"

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)

    model.to(device)
    if edge_index is not None:
        edge_index  = edge_index.to(device, non_blocking=True)
        edge_weight = edge_weight.to(device, non_blocking=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.get("learning_rate", 0.001))
    criterion = nn.BCELoss(reduction="none")
    # AMP scaler — only active on CUDA
    use_amp = device.type == "cuda"
    scaler  = GradScaler("cuda", enabled=use_amp)
    
    best_val_auc = 0
    patience = config.get("patience", 5)
    patience_counter = 0
    
    run_id = f"{args.dataset}_{args.split}_{args.model}_{args.graph_scope}_{args.graph}_seed{args.seed}"
    ckpt_dir = Path("results/checkpoints") / args.dataset / args.split / args.model / args.graph_scope / args.graph / str(args.seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = ckpt_dir / "best.pt"
    
    for epoch in range(config.get("epochs", 50)):
        model.train()
        train_loss = 0
        for q, r, mask, seq_len in train_loader:
            q    = q.to(device, non_blocking=True)
            r    = r.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=use_amp):
                if args.model == "gkt":
                    y_pred = model(q, r, edge_index, edge_weight)
                else:
                    y_pred = model(q, r)

                y_pred       = y_pred[:, :-1, :]
                target_r     = r[:, 1:].float()
                target_q     = q[:, 1:]
                target_mask  = mask[:, 1:]
                y_pred_g     = torch.gather(y_pred, 2, target_q.unsqueeze(2)).squeeze(2)

            loss         = criterion(y_pred_g.float(), target_r.float())
            loss         = (loss * target_mask).sum() / target_mask.sum()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            
        # Validation
        model.eval()
        val_preds, val_trues = [], []
        with torch.no_grad(), autocast("cuda", enabled=use_amp):
            for q, r, mask, seq_len in valid_loader:
                q    = q.to(device, non_blocking=True)
                r    = r.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                if args.model == "gkt":
                    y_pred = model(q, r, edge_index, edge_weight)
                else:
                    y_pred = model(q, r)

                y_pred       = y_pred[:, :-1, :]
                target_r     = r[:, 1:].float()
                target_q     = q[:, 1:]
                target_mask  = mask[:, 1:]
                y_pred_g     = torch.gather(y_pred, 2, target_q.unsqueeze(2)).squeeze(2)
                valid_idx    = target_mask == 1
                val_preds.extend(y_pred_g[valid_idx].float().cpu().tolist())
                val_trues.extend(target_r[valid_idx].float().cpu().tolist())
                
        val_metrics = compute_metrics(val_trues, val_preds)
        val_auc = val_metrics["auc"]
        print(f"Epoch {epoch}: Train Loss {train_loss/len(train_loader):.4f}, Val AUC {val_auc:.4f}")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
                
    # Test Evaluation
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    test_preds, test_trues, test_skills = [], [], []
    
    with torch.no_grad():
        for q, r, mask, seq_len in test_loader:
            q, r, mask = q.to(device), r.to(device), mask.to(device)
            if args.model == "gkt":
                y_pred = model(q, r, edge_index, edge_weight)
            else:
                y_pred = model(q, r)
            
            y_pred = y_pred[:, :-1, :]
            target_r = r[:, 1:].float()
            target_q = q[:, 1:]
            target_mask = mask[:, 1:]
            
            y_pred_gathered = torch.gather(y_pred, 2, target_q.unsqueeze(2)).squeeze(2)
            
            valid_indices = target_mask == 1
            test_preds.extend(y_pred_gathered[valid_indices].cpu().tolist())
            test_trues.extend(target_r[valid_indices].cpu().tolist())
            test_skills.extend(target_q[valid_indices].cpu().tolist())
            
    test_metrics = compute_metrics(test_trues, test_preds)
    print(f"Test Metrics: {test_metrics}")
    
    # Save test predictions
    pred_dir = Path("results/predictions") / args.dataset / args.split / args.model / args.graph_scope / args.graph / str(args.seed)
    pred_dir.mkdir(parents=True, exist_ok=True)
    
    # We lack student_id and question_id here, but we have skill_id and timestamps sequentially.
    # In a full implementation we'd track these. Let's do a simplified dataframe.
    pred_df = pd.DataFrame({
        "skill_id": test_skills,
        "y_true": test_trues,
        "y_prob": test_preds
    })
    # Add dummy cols for compatibility
    pred_df["student_id"] = 0
    pred_df["question_id"] = 0
    pred_df["timestamp"] = 0
    
    pred_df.to_csv(pred_dir / "test_predictions.csv", index=False)
    
    # Save Metrics
    metrics_path = Path("results/metrics") / f"{run_id}.json"
    save_metrics(test_metrics, metrics_path)
    
    # Save logs
    logs_dir = Path("results/logs") / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    with open(logs_dir / "config.json", "w") as f:
        json.dump(vars(args), f)
    with open(logs_dir / "metrics.json", "w") as f:
        json.dump(test_metrics, f)

if __name__ == "__main__":
    train_model()
