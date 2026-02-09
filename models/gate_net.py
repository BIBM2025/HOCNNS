import torch
import torch.nn as nn


class GateNet(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout, z_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        self.z = nn.Sequential(
            nn.Linear(hidden_dim, z_dim),
            nn.LayerNorm(z_dim),
            nn.GELU(),
        )

    def forward(self, x):
        h = self.trunk(x)
        g = torch.sigmoid(self.gate(h))
        z = self.z(h)
        return g, z