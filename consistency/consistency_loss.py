"""Training-time order-consistency loss: penalizes score(parent) < score(child).

Motivation: a function implies its ancestors, so valid predicted scores should
satisfy score(parent) >= score(child). This soft constraint during training
yields more monotone outputs whose thresholded sets are closer to order ideals.
"""
import torch
import torch.nn as nn


class OrderConsistencyLoss(nn.Module):
    """edges: each entry is (parent_idx, child_idx) indexing label_list."""

    def __init__(self, edges, reduction: str = "mean"):
        super().__init__()
        if len(edges) == 0:
            self.register_buffer("parent", torch.zeros(0, dtype=torch.long))
            self.register_buffer("child", torch.zeros(0, dtype=torch.long))
        else:
            parents = torch.tensor([e[0] for e in edges], dtype=torch.long)
            children = torch.tensor([e[1] for e in edges], dtype=torch.long)
            self.register_buffer("parent", parents)
            self.register_buffer("child", children)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """logits: (B, L). Returns the smoothed monotonicity violation penalty (soft hinge)."""
        if self.parent.numel() == 0:
            return logits.new_zeros(())
        sp = logits[:, self.parent]        # (B, E)
        sc = logits[:, self.child]         # (B, E)
        viol = torch.relu(sc - sp)         # violation when parent < child
        if self.reduction == "mean":
            return viol.mean()
        return viol.sum() / viol.numel()
