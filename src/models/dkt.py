import torch
import torch.nn as nn

class DKT(nn.Module):
    def __init__(self, num_skills, embed_dim=128, hidden_dim=128, num_layers=1, dropout=0.2):
        super(DKT, self).__init__()
        self.num_skills = num_skills
        self.hidden_dim = hidden_dim
        
        # We need embedding for skill * correctness. Correctness is 0 or 1.
        # So we can have 2 * num_skills embeddings.
        self.embedding = nn.Embedding(2 * num_skills, embed_dim)
        
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_dim, num_skills)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, r):
        # q: (batch_size, seq_len)
        # r: (batch_size, seq_len)
        # Shift inputs for prediction: we use past interactions to predict future
        # In typical DKT, input is q_{t}, r_{t}, output is predictions for t+1
        
        # x = q + num_skills * r
        x = q + self.num_skills * r
        emb = self.embedding(x)
        emb = self.dropout(emb)
        
        out, _ = self.rnn(emb)
        # out: (batch_size, seq_len, hidden_dim)
        
        logits = self.fc(out)
        # logits: (batch_size, seq_len, num_skills)
        return torch.sigmoid(logits)
