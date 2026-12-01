"""Update compression: top-k sparsification + 8-bit quantization + error feedback.

The update is flattened to one vector. Top-k keeps the k entries with the
largest magnitude; the kept values are quantized to 8 bits with a per-update
minimum and step (min-max uniform quantization). Error feedback keeps what was
not sent (dropped entries and rounding error) and adds it to the next update.

Wire size (bytes): 1 per kept value + positions + 8 for min and step (float32).
Positions use the cheaper of an index list (1 byte per index if the vector has
<= 256 entries, else 2 or 4) or a bitmap of ceil(D/8) bytes. The vector length
D is fixed by the model architecture, so it is not sent.
"""
from dataclasses import dataclass

import numpy as np

META_BYTES = 8  # min and step, float32


@dataclass
class Payload:
    indices: np.ndarray  # positions of kept entries, sorted
    values: np.ndarray   # uint8 codes if quantized, else float32 values
    lo: float
    step: float
    size: int            # D, length of the full vector
    quantized: bool

    def to_ndarrays(self) -> list[np.ndarray]:
        """Flower-transportable form."""
        meta = np.array([self.lo, self.step, self.size, float(self.quantized)], dtype=np.float64)
        return [self.indices, self.values, meta]

    @staticmethod
    def from_ndarrays(arrs: list[np.ndarray]) -> "Payload":
        idx, vals, meta = arrs
        return Payload(idx, vals, float(meta[0]), float(meta[1]), int(meta[2]), bool(meta[3]))


def flatten(weights: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([w.ravel() for w in weights]).astype(np.float64)


def unflatten(vec: np.ndarray, like: list[np.ndarray]) -> list[np.ndarray]:
    out, i = [], 0
    for w in like:
        out.append(vec[i:i + w.size].reshape(w.shape).astype(w.dtype))
        i += w.size
    return out


def index_bytes(size: int) -> int:
    return 1 if size <= 256 else 2 if size <= 65536 else 4


def compress(vec: np.ndarray, topk_frac: float, quantize: bool) -> Payload:
    d = vec.size
    k = d if topk_frac >= 1.0 else max(1, int(round(topk_frac * d)))
    idx = np.sort(np.argsort(-np.abs(vec), kind="stable")[:k]) if k < d else np.arange(d)
    idx = idx.astype(np.uint8 if index_bytes(d) == 1 else np.uint16 if index_bytes(d) == 2 else np.uint32)
    kept = vec[idx.astype(np.int64)]
    if not quantize:
        return Payload(idx, kept.astype(np.float32), 0.0, 0.0, d, False)
    lo, hi = float(kept.min()), float(kept.max())
    lo32 = float(np.float32(lo))
    step = float(np.float32((hi - lo32) / 255)) if hi > lo32 else 1.0
    codes = np.clip(np.round((kept - lo32) / step), 0, 255).astype(np.uint8)
    return Payload(idx, codes, lo32, step, d, True)


def decompress(p: Payload) -> np.ndarray:
    vec = np.zeros(p.size, dtype=np.float64)
    vals = p.lo + p.values.astype(np.float64) * p.step if p.quantized else p.values.astype(np.float64)
    vec[p.indices.astype(np.int64)] = vals
    return vec


def payload_bytes(p: Payload) -> int:
    k = p.indices.size
    value_bytes = k * (1 if p.quantized else 4)
    if k == p.size:
        pos_bytes = 0  # dense: positions implied
    else:
        pos_bytes = min(k * index_bytes(p.size), (p.size + 7) // 8)
    return value_bytes + pos_bytes + (META_BYTES if p.quantized else 0)


class ErrorFeedback:
    """Per-client residual: compress(update + residual); residual = (update + residual) - sent."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.residual: np.ndarray | None = None

    def step(self, vec: np.ndarray, topk_frac: float, quantize: bool) -> Payload:
        target = vec + self.residual if (self.enabled and self.residual is not None) else vec
        p = compress(target, topk_frac, quantize)
        if self.enabled:
            self.residual = target - decompress(p)
        return p
