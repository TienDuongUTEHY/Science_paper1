import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """Single Graph Convolutional layer with LayerNorm: H' = LN(sigma(D^{-1} A H W))."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.norm   = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, edge_index, edge_weight,
                num_nodes: int) -> torch.Tensor:
        if edge_index is None or edge_index.size(1) == 0:
            return self.norm(F.relu(self.linear(x)))

        src, dst = edge_index[0], edge_index[1]
        deg      = torch.zeros(num_nodes, device=x.device).scatter_add(0, src, edge_weight)
        deg_inv  = deg.pow(-1).clamp(max=1e4)
        w_norm   = edge_weight * deg_inv[src]

        agg = torch.zeros(num_nodes, x.size(1), device=x.device)
        agg.scatter_add_(0, dst.unsqueeze(1).expand(-1, x.size(1)),
                         x[src] * w_norm.unsqueeze(1))

        return self.norm(F.relu(self.linear(agg)))


class GKT(nn.Module):
    """
    Graph-augmented Knowledge Tracing (GKT) -- v2.

    Improvements over v1:
      - embed_dim / hidden_dim = 256
      - LayerNorm after every GCN layer and after LSTM
      - Residual connection: GCN output += projected input embedding
      - Correctness-signed input: +h for correct, -h for wrong
      - 2-layer LSTM with dropout
    """

    def __init__(self, num_skills: int, embed_dim: int = 256,
                 hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.num_skills = num_skills
        self.embed_dim  = embed_dim
        self.hidden_dim = hidden_dim

        # Interaction embedding: (skill, correct) -> embed_dim
        self.embedding = nn.Embedding(2 * num_skills, embed_dim)

        # GCN stack over skill graph
        self.gcn_layers = nn.ModuleList()
        gcn_in = embed_dim
        for _ in range(num_layers):
            self.gcn_layers.append(GCNLayer(gcn_in, hidden_dim))
            gcn_in = hidden_dim

        # Residual projection: embed_dim -> hidden_dim (if dims differ)
        self.res_proj = (
            nn.Linear(embed_dim, hidden_dim, bias=False)
            if embed_dim != hidden_dim else nn.Identity()
        )

        # LayerNorm after residual merge
        self.merge_norm = nn.LayerNorm(hidden_dim)

        # LSTM temporal model (2-layer with dropout)
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        # Post-LSTM LayerNorm
        self.rnn_norm = nn.LayerNorm(hidden_dim)

        self.fc      = nn.Linear(hidden_dim, num_skills)
        self.dropout = nn.Dropout(dropout)

    # ── Graph-aware skill embeddings ──────────────────────
    def _graph_skill_emb(self, edge_index, edge_weight):
        """Return GCN-updated skill embeddings (num_skills x hidden_dim)."""
        skill_feat = self.embedding.weight[:self.num_skills]   # (S, embed_dim)
        h = skill_feat
        for gcn in self.gcn_layers:
            h = gcn(h, edge_index, edge_weight, self.num_skills)
            h = self.dropout(h)
        # Residual: projected raw embedding + GCN output
        h = self.merge_norm(h + self.res_proj(skill_feat))
        return h                                               # (S, hidden_dim)

    # ── Forward ───────────────────────────────────────────
    def forward(self, q: torch.Tensor, r: torch.Tensor,
                edge_index, edge_weight) -> torch.Tensor:
        """
        q : (B, T)  skill ids (0-indexed)
        r : (B, T)  correctness {0, 1}
        Returns (B, T, num_skills) sigmoid probabilities.
        """
        # 1. Graph-aware skill embeddings
        skill_h = self._graph_skill_emb(edge_index, edge_weight)  # (S, H)

        # 2. Correctness-signed input: correct -> +h, wrong -> -h
        sign      = (2 * r.float() - 1).unsqueeze(-1)             # (B, T, 1)
        rnn_input = skill_h[q] * sign                             # (B, T, H)
        rnn_input = self.dropout(rnn_input)

        # 3. LSTM
        out, _ = self.rnn(rnn_input)                              # (B, T, H)
        out    = self.rnn_norm(out)

        # 4. Per-skill output
        logits = self.fc(self.dropout(out))                       # (B, T, S)
        return torch.sigmoid(logits)
