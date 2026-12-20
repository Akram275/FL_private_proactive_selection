"""Pairwise contingency tables over fixed public domains, and their DP release.

Layout. For V released variables with public domain sizes d_1..d_V, a client
releases the M = V(V-1)/2 tables N(X_a, X_b), a < b, flattened into one vector
of length D = sum_{a<b} d_a d_b. One record adds exactly 1 to one cell of every
table, so the L2 sensitivity of the whole vector is sqrt(M) (add/remove
adjacency).

Release. Each client adds i.i.d. N(0, sigma^2) noise to every cell once. Everything
the server does afterwards (summing clients, projecting, estimating MI, searching)
is post-processing of these vectors and costs no additional privacy.

Projection. Noisy tables may contain negative cells. We aggregate first (the noise
of a k-client union has std sqrt(k) sigma, while its counts grow like k n) and
project the union table onto {x >= 0, sum x = sum of the noisy table} afterwards.
Plug-in entropies only depend on x / sum(x), so this projection is the identity
whenever all noisy cells are positive (CODE_REVIEW D3).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Layout:
    names: List[str]
    sizes: List[int]
    pairs: List[Tuple[int, int]]          # (a, b) with a < b, indices into names
    offsets: np.ndarray                   # start of each table in the flat vector
    shapes: List[Tuple[int, int]]

    @classmethod
    def build(cls, names: Sequence[str], sizes: Sequence[int],
              pairs: Optional[Sequence[Tuple[int, int]]] = None) -> "Layout":
        names, sizes = list(names), [int(s) for s in sizes]
        pairs = list(pairs) if pairs is not None else list(combinations(range(len(names)), 2))
        shapes = [(sizes[a], sizes[b]) for a, b in pairs]
        cells = [da * db for da, db in shapes]
        offsets = np.concatenate([[0], np.cumsum(cells)[:-1]]).astype(np.int64)
        return cls(names, sizes, pairs, offsets, shapes)

    @property
    def M(self) -> int:
        return len(self.pairs)

    @property
    def D(self) -> int:
        return int(sum(a * b for a, b in self.shapes))

    def index(self, a: str, b: str) -> int:
        ia, ib = self.names.index(a), self.names.index(b)
        key = (min(ia, ib), max(ia, ib))
        return self.pairs.index(key)

    def table(self, vec: np.ndarray, m: int) -> np.ndarray:
        """View of table m of a flat vector (last axis), shape [..., d_a, d_b]."""
        o = self.offsets[m]
        da, db = self.shapes[m]
        return vec[..., o:o + da * db].reshape(*vec.shape[:-1], da, db)


def pair_set(schema, mode: str = "all") -> List[Tuple[int, int]]:
    """Which pairwise tables are released.
    all      : every pair of released variables (M = V(V-1)/2), as in the submission.
    targeted : only the pairs the objective needs without the redundancy term,
               (X, T), (S, T), (S, X) and (S, S'). Fewer tables -> smaller sigma."""
    names = schema.variables
    if mode == "all":
        return list(combinations(range(len(names)), 2))
    if mode != "targeted":
        raise ValueError(mode)
    T, S = schema.target, set(schema.sensitive)
    out = []
    for a, b in combinations(range(len(names)), 2):
        na, nb = names[a], names[b]
        if T in (na, nb) or na in S or nb in S:
            out.append((a, b))
    return out


def layout_for(schema, mode: str = "all") -> "Layout":
    return Layout.build(schema.variables, schema.sizes(), pair_set(schema, mode))


def client_counts(codes: np.ndarray, layout: Layout) -> np.ndarray:
    """Exact counts of every pairwise table. codes: int [n, V] -> float64 [D]."""
    out = np.zeros(layout.D, dtype=np.float64)
    for m, (a, b) in enumerate(layout.pairs):
        da, db = layout.shapes[m]
        idx = codes[:, a] * db + codes[:, b]
        o = layout.offsets[m]
        out[o:o + da * db] = np.bincount(idx, minlength=da * db)
    return out


@dataclass
class Release:
    """What the server holds after Phase 1: one noisy vector per client."""
    layout: Layout
    noisy: np.ndarray          # [N, D]
    sigma: float
    clients: List[str]
    exact: Optional[np.ndarray] = None   # [N, D], kept only for analysis/oracle runs

    @property
    def N(self) -> int:
        return self.noisy.shape[0]

    def n_hat(self) -> np.ndarray:
        """Per-client size estimate: mean of the M noisy table totals (post-processing).
        Its std is sigma * sqrt(mean cells per table / M)."""
        tot = np.stack([self.layout.table(self.noisy, m).sum(axis=(-1, -2))
                        for m in range(self.layout.M)], axis=1)
        return tot.mean(axis=1)


def privatize(counts: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma == 0:
        return counts.astype(np.float64).copy()
    return counts + rng.normal(0.0, sigma, size=counts.shape)


def make_release(client_codes: Dict[str, np.ndarray], layout: Layout, sigma: float,
                 seed: int, keep_exact: bool = True) -> Release:
    """Each client draws its own noise from an independent stream (seeded per client)."""
    names = list(client_codes)
    exact = np.stack([client_counts(client_codes[c], layout) for c in names])
    ss = np.random.SeedSequence(seed).spawn(len(names))
    noisy = np.stack([privatize(exact[i], sigma, np.random.default_rng(ss[i]))
                      for i in range(len(names))])
    return Release(layout, noisy, sigma, names, exact if keep_exact else None)
