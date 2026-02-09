import torch
import torch.nn as nn
import torch.nn.functional as F


class ScorePool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scorer = nn.Linear(dim, 1)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)

    def forward(self, tokens):
        scores = self.scorer(tokens).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        return pooled, weights