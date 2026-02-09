class Trainer:
    """
    Encapsulates one training epoch.
    """

    def __init__(self, model, optimizer, scaler, ema, cfg):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.ema = ema
        self.cfg = cfg

    def train_one_epoch(self, loader, device):
        self.model.train()
        total_loss = 0.0

        for fmri, msn, sfc, y, _ in loader:
            fmri, msn, sfc, y = (
                fmri.to(device),
                msn.to(device),
                sfc.to(device),
                y.to(device),
            )

            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                logits, aux = self.model(fmri, msn, sfc)
                loss = self._compute_loss(logits, aux, y)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.ema.update(self.model)
            total_loss += loss.item()

        return total_loss / len(loader)