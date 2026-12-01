"""Mini-batch training and prediction for the MLP on standardized inputs and target."""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)  # small model: one thread is faster and keeps runs reproducible


def train(model: nn.Module, x: np.ndarray, y: np.ndarray, cfg: dict, seed: int,
          mu: float = 0.0, global_weights: list[np.ndarray] | None = None) -> list[float]:
    """Adam on MSE for cfg['epochs'] epochs; returns the mean MSE of each epoch.

    With mu > 0 this is the FedProx local objective:
    MSE + (mu/2) * ||w - w_global||^2, where w_global is fixed for the round.
    """
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    bs = cfg["batch_size"]
    anchor = None
    if mu > 0:
        assert global_weights is not None, "FedProx needs the round's global weights"
        anchor = [torch.as_tensor(w, dtype=torch.float32) for w in global_weights]
    history = []
    model.train()
    for _ in range(cfg["epochs"]):
        order = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(xt), bs):
            idx = order[i:i + bs]
            mse = nn.functional.mse_loss(model(xt[idx]), yt[idx])
            loss = mse
            if anchor is not None:
                prox = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
                loss = mse + 0.5 * mu * prox
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += mse.item() * len(idx)
        history.append(total / len(xt))
    return history


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.as_tensor(x, dtype=torch.float32)).numpy()
