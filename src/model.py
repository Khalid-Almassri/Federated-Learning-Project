"""Small MLP for per-harvest yield, plus helpers to move weights as NumPy arrays."""
import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 16, layers: int = 1):
        super().__init__()
        blocks, d = [], in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        blocks.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build(in_dim: int, cfg: dict, seed: int) -> MLP:
    torch.manual_seed(seed)
    return MLP(in_dim, cfg["hidden"], cfg["layers"])


def get_weights(model: nn.Module) -> list[np.ndarray]:
    return [p.detach().cpu().numpy().copy() for p in model.state_dict().values()]


def set_weights(model: nn.Module, weights: list[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    model.load_state_dict({k: torch.as_tensor(w) for k, w in zip(keys, weights)}, strict=True)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
