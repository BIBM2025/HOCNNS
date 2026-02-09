import numpy as np
import torch.nn as nn


class EarlyStopping:
    def __init__(self, patience, delta, window, min_epochs):
        self.patience = patience
        self.delta = delta
        self.window = max(1, window)
        self.min_epochs = min_epochs
        self.counter = 0
        self.best_score = None
        self.best_state = None
        self.history = []
        self.stop = False

    def __call__(self, metric, model: nn.Module, epoch: int):
        self.history.append(metric)
        score = np.mean(self.history[-self.window:])

        if epoch < self.min_epochs:
            return

        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score
            self.best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True