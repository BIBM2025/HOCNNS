import torch
import torch.nn.functional as F
import numpy as np


def entropy(w, eps=1e-8):
    w = w.clamp_min(eps)
    return -(w * w.log()).sum(dim=1).mean()


def target_entropy_loss(w, k):
    return (entropy(w) - np.log(max(2, k))) ** 2


def roi_group_consistency_loss(w, y, eps=1e-8):
    y = y.view(-1)
    w = w.clamp_min(eps)
    w = w / w.sum(dim=1, keepdim=True)
    losses = []
    for c in torch.unique(y):
        m = y == c
        if m.sum() < 2:
            continue
        proto = w[m].mean(0, keepdim=True)
        proto = proto / proto.sum()
        kl = (w[m] * (w[m].log() - proto.log())).sum(1).mean()
        losses.append(kl)
    return torch.stack(losses).mean() if losses else torch.zeros((), device=w.device)