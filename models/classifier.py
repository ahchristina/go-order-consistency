"""Multi-label protein function classifier: an MLP on ESM-2 embeddings that
outputs logits for each GO term."""
import torch
import torch.nn as nn


class FunctionClassifier(nn.Module):
    def __init__(self, in_dim: int, num_labels: int, hidden_dim: int = 1024,
                 dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
