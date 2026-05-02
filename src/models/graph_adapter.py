import pandas as pd
import torch

def load_graph(graph_path, num_skills):
    """
    Load a graph from CSV and convert it to edge_index and edge_weight
    for torch_geometric or similar models.
    """
    try:
        df = pd.read_csv(graph_path)
    except FileNotFoundError:
        return torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.float)
        
    if df.empty:
        return torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.float)
        
    src = torch.tensor(df['src_skill_id'].values, dtype=torch.long)
    dst = torch.tensor(df['dst_skill_id'].values, dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)
    
    if 'weight' in df.columns:
        edge_weight = torch.tensor(df['weight'].values, dtype=torch.float)
    else:
        edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)
        
    return edge_index, edge_weight
