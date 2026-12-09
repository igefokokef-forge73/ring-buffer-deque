"""Bounded ring buffer with nearest-rank quantile latency reporting."""
from __future__ import annotations

import math
from collections import deque


class LatencyRingBuffer:
    def __init__(self, maxlen: int = 1024) -> None:
        if maxlen <= 0:
            raise ValueError("maxlen must be > 0")
        self._samples: deque[float] = deque(maxlen=maxlen)

    def push(self, latency_ms: float) -> None:
        self._samples.append(float(latency_ms))

    def quantile(self, q: float) -> float:
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0.0, 1.0]")
        if not self._samples:
            return 0.0
        ordered = sorted(self._samples)
        idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
        return round(ordered[idx], 3)

    def snapshot(self) -> dict[str, float]:
        return {"count": float(len(self._samples)), "p50": self.quantile(0.5), "p95": self.quantile(0.95), "p99": self.quantile(0.99)}
