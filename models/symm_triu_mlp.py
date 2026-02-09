import torch
import torch.nn as nn


class SymmetricTriuMLPEncoder(nn.Module):
    """
    Encode a symmetric connectivity matrix by extracting its upper triangular
    entries and applying an MLP.
    """

    def __init__(
        self,
        n_roi: int,
        out_dim: int,
        hidden_dim: int,
        dropout: float,
        include_diagonal: bool = False,
    ):
        super().__init__()

        offset = 0 if include_diagonal else 1
        triu = torch.triu_indices(n_roi, n_roi, offset=offset)
        self.register_buffer("triu_i", triu[0], persistent=False)
        self.register_buffer("triu_j", triu[1], persistent=False)

        in_dim = triu.size(1)

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, N, N)

        Returns:
            Tensor of shape (B, out_dim)
        """
        x = 0.5 * (x + x.transpose(-1, -2))
        v = x[:, self.triu_i, self.triu_j]
        return self.net(v)