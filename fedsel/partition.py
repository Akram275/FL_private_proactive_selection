"""Controlled heterogeneity: re-partition a pooled dataset into N clients.

Regimes (the standard FL simulations, Hsu et al. 2019, McMahan et al. 2017, and the
settings requested by the NDSS reviewers):

  iid                       uniform random split, equal sizes
  label:<alpha>             label skew, client class proportions ~ Dirichlet(alpha)
  feature:<col>:<alpha>     feature skew, proportions of the codes of one public variable
                            (e.g. AGEP or RAC1P) ~ Dirichlet(alpha)
  quantity:<s>              IID content, client sizes ~ LogNormal(0, s)
  classes:<c>               pathological: every client holds c classes only (c=1 -> 1-class)
  grouplabel:<col>:<alpha>  joint skew of a sensitive attribute and the label, proportions of the (S, T)
                            cells ~ Dirichlet(alpha): clients differ in how the label depends on S
  biased:<m>:<col>:<code>:<r>  IID pool, and in the last m clients every positive record of group
                            <col> = <code> is relabelled negative with probability r (historically biased
                            labels, applied by fedsel.partition.apply_label_bias), test labels unchanged
  outliers:<m>:<kind>       IID pool + m outlier clients that hold only records of one label
                            (kind=label) or of one minority group (kind=group:<col>:<code>)

Every function returns a list of index arrays (one per client) into the pooled data,
drawn from an explicit rng. Clients never share records.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def _split_by_proportions(idx_by_cat: Sequence[np.ndarray], props: np.ndarray,
                          rng: np.random.Generator) -> List[np.ndarray]:
    """props [N, C]: share of category c given to client i (columns sum to 1)."""
    N = props.shape[0]
    parts: List[List[np.ndarray]] = [[] for _ in range(N)]
    for c, idx in enumerate(idx_by_cat):
        idx = rng.permutation(idx)
        cuts = (np.cumsum(props[:, c]) * len(idx)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idx, cuts)):
            parts[i].append(chunk)
    return [np.concatenate(p) if p else np.array([], dtype=np.int64) for p in parts]


def iid(n: int, N: int, rng: np.random.Generator) -> List[np.ndarray]:
    return [np.sort(p) for p in np.array_split(rng.permutation(n), N)]


def dirichlet_on(cats: np.ndarray, N: int, alpha: float, rng: np.random.Generator,
                 min_size: int = 50) -> List[np.ndarray]:
    """Dirichlet skew on a categorical array (labels or a feature's codes), client-wise
    formulation of Hsu et al. (2019): every client has n/N records whose category mix is
    q_i ~ Dirichlet(alpha * C * p), with p the pooled category distribution (this is
    Dirichlet(alpha * 1) for balanced categories, and q_i -> p as alpha -> infinity).
    Records are drawn without replacement, and shortfalls caused by exhausted categories
    are filled with the categories that remain."""
    values, counts = np.unique(cats, return_counts=True)
    p = counts / counts.sum()
    pools = [list(rng.permutation(np.flatnonzero(cats == v))) for v in values]
    size = len(cats) // N
    out = {}
    for i in rng.permutation(N):
        q = rng.dirichlet(np.maximum(alpha * len(values) * p, 1e-3))
        want = np.floor(q * size).astype(int)
        want[np.argmax(q)] += size - want.sum()
        got = []
        for c in range(len(values)):
            take = min(want[c], len(pools[c]))
            got += pools[c][:take]
            del pools[c][:take]
        short = size - len(got)
        for c in np.argsort(-q):       # fill with the remaining categories, preferred first
            if short <= 0:
                break
            take = min(short, len(pools[c]))
            got += pools[c][:take]
            del pools[c][:take]
            short -= take
        out[i] = np.sort(np.array(got, dtype=np.int64))
    parts = [out[i] for i in range(N)]
    if min(len(q) for q in parts) < min_size:
        raise RuntimeError("client below min_size")
    return parts


def quantity_skew(n: int, N: int, s: float, rng: np.random.Generator,
                  min_size: int = 50) -> List[np.ndarray]:
    w = rng.lognormal(0.0, s, size=N)
    sizes = np.maximum((w / w.sum() * (n - N * min_size)).astype(int) + min_size, min_size)
    perm = rng.permutation(n)
    cuts = np.cumsum(sizes)[:-1]
    cuts = cuts[cuts < n]
    return [np.sort(p) for p in np.split(perm[:sizes.sum()], cuts)][:N]


def pathological(y: np.ndarray, N: int, c: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Shard partition of McMahan et al. (2017): records sorted by label are cut into N*c
    shards, and every client receives c random shards, hence at most c classes."""
    order = np.lexsort((rng.random(len(y)), y))
    shards = np.array_split(order, N * c)
    perm = rng.permutation(N * c)
    return [np.sort(np.concatenate([shards[j] for j in perm[i * c:(i + 1) * c]])) for i in range(N)]


def with_outliers(n_pool: np.ndarray, special: np.ndarray, N: int, m: int,
                  rng: np.random.Generator) -> List[np.ndarray]:
    """IID split of `n_pool` indices into N - m clients, plus m clients that only hold
    indices from `special` (records of one label or of one minority group). Returns the
    outlier clients last."""
    special = rng.permutation(special)
    take = min(len(special), max(1, len(n_pool) // N) * m)
    out_idx = special[:take]
    rest = np.setdiff1d(n_pool, out_idx)
    parts = [np.sort(p) for p in np.array_split(rng.permutation(rest), N - m)]
    parts += [np.sort(p) for p in np.array_split(out_idx, m)]
    return parts


def make_partition(spec: str, y: np.ndarray, codes: np.ndarray, names: Sequence[str], N: int,
                   rng: np.random.Generator) -> List[np.ndarray]:
    """Parse a regime string (see module docstring). `codes` [n, V] are public codes with
    column names `names` (used by feature: and group: regimes)."""
    parts = spec.split(":")
    kind = parts[0]
    n = len(y)
    if kind == "iid":
        return iid(n, N, rng)
    if kind == "label":
        return dirichlet_on(y, N, float(parts[1]), rng)
    if kind == "feature":
        col = list(names).index(parts[1])
        return dirichlet_on(codes[:, col], N, float(parts[2]), rng)
    if kind == "quantity":
        return quantity_skew(n, N, float(parts[1]), rng)
    if kind == "classes":
        return pathological(y, N, int(parts[1]), rng)
    if kind == "grouplabel":           # Dirichlet skew on the joint cells of a sensitive attribute and the label
        col = list(names).index(parts[1])
        return dirichlet_on(codes[:, col] * (int(y.max()) + 1) + y, N, float(parts[2]), rng)
    if kind == "biased":               # IID pool; label flips of the last m clients are applied by the caller
        return iid(n, N, rng)
    if kind == "outliers":
        m = int(parts[1])
        if parts[2] == "label":
            minority = np.argmin(np.bincount(y))
            special = np.flatnonzero(y == minority)
        elif parts[2] == "group":
            col = list(names).index(parts[3])
            special = np.flatnonzero(codes[:, col] == int(parts[4]))
        else:
            raise ValueError(spec)
        return with_outliers(np.arange(n), special, N, m, rng)
    raise ValueError(spec)


def heterogeneity_stats(parts: List[np.ndarray], y: np.ndarray) -> dict:
    """Label-distribution heterogeneity of a partition: size-weighted generalized JSD
    I(C; Y) in nats, and the size spread."""
    sizes = np.array([len(p) for p in parts], dtype=float)
    pi = sizes / sizes.sum()
    K = int(y.max()) + 1
    P = np.stack([np.bincount(y[p], minlength=K) / max(len(p), 1) for p in parts])
    pooled = (pi[:, None] * P).sum(0)

    def H(q):
        q = q[q > 0]
        return float(-(q * np.log(q)).sum())
    jsd = H(pooled) - float(sum(pi[i] * H(P[i]) for i in range(len(parts))))
    return {"I_C_Y": jsd, "size_min": int(sizes.min()), "size_max": int(sizes.max())}


def apply_label_bias(spec: str, parts: List[np.ndarray], y: np.ndarray, codes: np.ndarray,
                     names: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """For a biased:<m>:<col>:<code>:<r> regime, returns a copy of y in which the positive records of
    group <col> = <code> held by the last m clients are relabelled negative with probability r."""
    _, m, col, code, r = spec.split(":")
    j = list(names).index(col)
    y = y.copy()
    for p in parts[len(parts) - int(m):]:
        hit = p[(y[p] == 1) & (codes[p, j] == int(code))]
        y[hit[rng.random(len(hit)) < float(r)]] = 0
    return y
