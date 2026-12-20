"""Per-round client participation strategies (reactive baselines), numpy port of the
original FL_training/client_selection.py without TensorFlow, with an explicit rng
so that every run is reproducible (CODE_REVIEW E3).

Every selector chooses `m` clients per round among a pool of `n` clients.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class Selector:
    def __init__(self, n: int, m: int, rng: np.random.Generator):
        self.n, self.m, self.rng, self.t = n, max(1, min(m, n)), rng, 0

    def select(self) -> List[int]:
        raise NotImplementedError

    def update(self, selected: Sequence[int], losses: Optional[Dict[int, float]] = None) -> None:
        self.t += 1


class FullParticipation(Selector):
    def select(self) -> List[int]:
        return list(range(self.n))


class UniformSelector(Selector):
    def select(self) -> List[int]:
        return list(self.rng.choice(self.n, self.m, replace=False))


class FedSamplingSelector(Selector):
    """Size-proportional sampling without replacement (Qi et al., IJCAI 2023)."""
    def __init__(self, n, m, rng, sizes: Sequence[int]):
        super().__init__(n, m, rng)
        s = np.asarray(sizes, dtype=float)
        self.p = s / s.sum()

    def select(self) -> List[int]:
        return list(self.rng.choice(self.n, self.m, replace=False, p=self.p))


class UCBSelector(Selector):
    """UCB-CS (Cho et al. 2020): highest EMA loss + exploration bonus."""
    def __init__(self, n, m, rng, c: float = 1.0, decay: float = 0.9):
        super().__init__(n, m, rng)
        self.c, self.decay = c, decay
        self.est = np.full(n, np.inf)
        self.cnt = np.zeros(n)

    def select(self) -> List[int]:
        t = self.t + 1
        bonus = np.where(self.cnt > 0, self.c * np.sqrt(np.log(t) / np.maximum(self.cnt, 1)), np.inf)
        score = np.where(np.isinf(self.est), np.inf, self.est + bonus)
        # random tie-breaking among unexplored clients
        order = np.lexsort((self.rng.random(self.n), -score))
        return list(order[:self.m])

    def update(self, selected, losses=None):
        for i in selected:
            self.cnt[i] += 1
            if losses and i in losses:
                l = losses[i]
                self.est[i] = l if np.isinf(self.est[i]) else self.decay * self.est[i] + (1 - self.decay) * l
        super().update(selected, losses)


class ThresholdSelector(Selector):
    """Loss-threshold selection with O-U extrapolation of stale losses (after Ribero &
    Vikalo 2020). Round 0 selects everybody, later rounds the top-m above the percentile."""
    def __init__(self, n, m, rng, percentile: float = 50.0, theta: float = 0.5):
        super().__init__(n, m, rng)
        self.pct, self.theta = percentile, theta
        self.est = np.full(n, np.inf)
        self.last = np.zeros(n)
        self.mean = 1.0

    def select(self) -> List[int]:
        if self.t == 0:
            return list(range(self.n))
        age = self.t - self.last
        fin = np.isfinite(self.est)
        decay = np.exp(-self.theta * age)
        est = np.where(fin, self.est * decay + self.mean * (1 - decay), self.est)
        thr = np.percentile(est[np.isfinite(est)], self.pct) if fin.any() else -np.inf
        cand = np.flatnonzero(est >= thr)
        cand = cand[np.argsort(-est[cand])][:self.m]
        return list(cand) if len(cand) else [int(np.argmax(est))]

    def update(self, selected, losses=None):
        if losses:
            for i, l in losses.items():
                self.est[i] = l
                self.last[i] = self.t + 1
            self.mean = float(np.mean(list(losses.values())))
        super().update(selected, losses)


def make_selector(name: str, n: int, m: int, rng: np.random.Generator,
                  sizes: Optional[Sequence[int]] = None) -> Selector:
    if name in ("full", "none"):
        return FullParticipation(n, n, rng)
    if name == "uniform":
        return UniformSelector(n, m, rng)
    if name == "fedsampling":
        return FedSamplingSelector(n, m, rng, sizes)
    if name == "ucb":
        return UCBSelector(n, m, rng)
    if name == "threshold":
        return ThresholdSelector(n, m, rng)
    raise ValueError(name)
