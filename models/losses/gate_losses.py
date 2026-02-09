import torch
import torch.nn.functional as F


def gate_regularization_loss(
    gates: torch.Tensor,
    margin: float,
    lower: float,
    upper: float,
):
    """
    Encourage gate separation and avoid saturation.

    Args:
        gates: Tensor of shape (B, 2)
    """
    g_f, g_s = gates[:, 0], gates[:, 1]

    separation = F.relu(margin - torch.abs(g_f - g_s)).pow(2).mean()
    bounds = (
        F.relu(lower - g_f).pow(2)
        + F.relu(g_f - upper).pow(2)
        + F.relu(lower - g_s).pow(2)
        + F.relu(g_s - upper).pow(2)
    ).mean()

    return bounds, separation