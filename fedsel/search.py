"""Search over size-k federations: simulated annealing, local search, exhaustive.

Every search only calls `obj(subsets)` on batches of sorted index arrays, so that
candidate evaluations are vectorised (the "parallel trial evaluation" promised in
the NDSS rebuttal).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import combinations, islice
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Obj = Callable[[np.ndarray], np.ndarray]


@dataclass
class SearchResult:
    best: np.ndarray
    value: float
    evals: int
    seconds: float
    trace: List[float] = field(default_factory=list)
    top: Optional[List[Tuple[float, Tuple[int, ...]]]] = None


class _Cache:
    def __init__(self, obj: Obj):
        self.obj, self.d, self.evals = obj, {}, 0

    def __call__(self, subsets: np.ndarray) -> np.ndarray:
        keys = [tuple(s) for s in subsets]
        todo = [i for i, k in enumerate(keys) if k not in self.d]
        if todo:
            vals = self.obj(subsets[todo])
            self.evals += len(todo)
            for i, v in zip(todo, vals):
                self.d[keys[i]] = float(v)
        return np.array([self.d[k] for k in keys])


def _swap(W: np.ndarray, out_pos: int, new: int) -> np.ndarray:
    W2 = W.copy()
    W2[out_pos] = new
    return np.sort(W2)


def all_neighbours(W: np.ndarray, N: int) -> np.ndarray:
    outside = np.setdiff1d(np.arange(N), W)
    return np.stack([_swap(W, p, c) for p in range(len(W)) for c in outside])


def simulated_annealing(obj: Obj, N: int, k: int, seed: int = 0, T0: Optional[float] = None,
                        alpha: float = 0.95, levels: int = 120, per_level: Optional[int] = None,
                        batch: int = 32, init: Optional[np.ndarray] = None) -> SearchResult:
    """Metropolis SA with single-swap moves and a geometric schedule.

    Each step draws `batch` random swaps, evaluates them in one call, and applies the
    Metropolis test to them in order: the first accepted move is taken and the rest are
    discarded (speculative evaluation, same chain law as sequential SA).
    T0 defaults to the median |Delta| of random swaps from the initial state, so the
    schedule is scale-free (the objective scale changes with the noise level)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    f = _Cache(obj)
    W = np.sort(init if init is not None else rng.choice(N, k, replace=False))
    fW = f(W[None])[0]
    best, fbest = W.copy(), fW
    if T0 is None:
        nb = all_neighbours(W, N)
        T0 = float(np.median(np.abs(f(nb) - fW))) + 1e-12
    T = T0
    per_level = per_level or k * (N - k)
    trace = [fbest]
    for _ in range(levels):
        done = 0
        while done < per_level:
            props = []
            for _ in range(batch):
                p = rng.integers(k)
                c = rng.choice(np.setdiff1d(np.arange(N), W))
                props.append(_swap(W, p, c))
            props = np.stack(props)
            vals = f(props)
            for j in range(batch):
                done += 1
                d = vals[j] - fW
                if d <= 0 or rng.random() < math.exp(-d / T):
                    W, fW = props[j], vals[j]
                    if fW < fbest:
                        best, fbest = W.copy(), fW
                    break
                if done >= per_level:
                    break
        T *= alpha
        trace.append(fbest)
    return SearchResult(best, float(fbest), f.evals, time.time() - t0, trace)


def local_search(obj: Obj, N: int, k: int, seed: int = 0, restarts: int = 5,
                 init: Optional[np.ndarray] = None) -> SearchResult:
    """Best-improvement swap descent from `restarts` random starts (or from `init`)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    f = _Cache(obj)
    best, fbest = None, math.inf
    starts = [np.sort(init)] if init is not None else [np.sort(rng.choice(N, k, replace=False))
                                                       for _ in range(restarts)]
    for W in starts:
        fW = f(W[None])[0]
        while True:
            nb = all_neighbours(W, N)
            v = f(nb)
            j = int(np.argmin(v))
            if v[j] < fW - 1e-15:
                W, fW = nb[j], v[j]
            else:
                break
        if fW < fbest:
            best, fbest = W, fW
    return SearchResult(best, float(fbest), f.evals, time.time() - t0)


def exhaustive(obj: Obj, N: int, k: int, batch: int = 8192, keep_top: int = 100,
               keep_all: bool = False) -> SearchResult:
    """Evaluate every size-k subset (feasible for C(N,k) up to a few million)."""
    t0 = time.time()
    it = combinations(range(N), k)
    top: List[Tuple[float, Tuple[int, ...]]] = []
    allv = [] if keep_all else None
    n = 0
    while True:
        chunk = np.array(list(islice(it, batch)), dtype=np.int64)
        if len(chunk) == 0:
            break
        v = obj(chunk)
        n += len(chunk)
        if keep_all:
            allv.append(v)
        j = np.argsort(v)[:keep_top]
        top.extend((float(v[i]), tuple(chunk[i])) for i in j)
        top = sorted(top)[:keep_top]
    res = SearchResult(np.array(top[0][1]), top[0][0], n, time.time() - t0, top=top)
    if keep_all:
        res.trace = list(np.concatenate(allv))
    return res


def local_search_sampled(obj: Obj, N: int, k: int, seed: int = 0, restarts: int = 3, batch: int = 2048,
                         init: Optional[np.ndarray] = None) -> SearchResult:
    """Swap local search for large pools (thousands of clients). The k(N-k) swap neighbours are
    scanned in a random order, in batches, and the search moves to the best neighbour of the first
    batch that improves the objective. It stops at a federation none of whose neighbours improves
    it (a full scan), i.e. at the same kind of local optimum as `local_search`, without evaluating
    every neighbour at every step."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    evals = 0
    best, fbest = None, math.inf
    starts = [np.sort(init)] if init is not None else [np.sort(rng.choice(N, k, replace=False))
                                                       for _ in range(restarts)]
    for W in starts:
        fW = float(obj(W[None])[0]); evals += 1
        while True:
            out_set = np.setdiff1d(np.arange(N), W)
            order = rng.permutation(k * (N - k))
            moved = False
            for i in range(0, len(order), batch):
                o = order[i:i + batch]
                nb = np.repeat(W[None], len(o), 0)
                nb[np.arange(len(o)), o // (N - k)] = out_set[o % (N - k)]
                nb.sort(1)
                v = obj(nb); evals += len(o)
                j = int(np.argmin(v))
                if v[j] < fW - 1e-12 * max(1.0, abs(fW)):
                    W, fW, moved = nb[j], float(v[j]), True
                    break
            if not moved:
                break
        if fW < fbest:
            best, fbest = W, fW
    return SearchResult(best, float(fbest), evals, time.time() - t0)
