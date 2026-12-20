import numpy as np
import torch
from fedsel.domains import TaskSchema, VARS
from fedsel.tables import Layout, client_counts, layout_for, make_release
from fedsel.objective import Objective, Weights
from fedsel.search import exhaustive, local_search, simulated_annealing


def _toy(N=10, seed=0):
    rng = np.random.default_rng(seed)
    sch = TaskSchema("toy", ["SEX", "MAR", "DIS"], sensitive=["SEX"])
    clients = {}
    for i in range(N):
        n = int(rng.integers(500, 3000))
        sex = rng.integers(0, 2, n); mar = rng.integers(0, 5, n); dis = rng.integers(0, 2, n)
        flip = rng.random() * 0.4
        lab = np.where(rng.random(n) < 0.6 - flip, dis, rng.integers(0, 2, n))
        lab = np.where(rng.random(n) < flip, sex, lab)
        clients[f"c{i}"] = np.stack([sex, mar, dis, lab], 1)
    return sch, clients


def test_fixed_domains_give_identical_shapes():
    sch, cl = _toy()
    lay = layout_for(sch)
    shapes = {client_counts(c, lay).shape for c in cl.values()}
    assert shapes == {(lay.D,)}
    assert lay.M == 6


def test_heterogeneity_is_partition_sensitive():
    """Same pooled table, different partition -> same PFL terms except het (NDSS D, W1)."""
    sch = TaskSchema("toy", ["SEX", "DIS"], sensitive=["SEX"])
    rng = np.random.default_rng(0)
    n = 6000
    data = np.stack([rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)], 1)
    iid = {f"a{i}": data[i::3] for i in range(3)}
    order = np.lexsort((data[:, 2], data[:, 0]))
    skew = {f"b{i}": data[order][i * 2000:(i + 1) * 2000] for i in range(3)}
    lay = layout_for(sch)
    rel = make_release({**iid, **skew}, lay, sigma=0.0, seed=0)
    o = Objective(rel, sch)
    t = o.terms(np.array([[0, 1, 2], [3, 4, 5]]))
    for k in ["rel", "dir", "prx"]:
        assert abs(t[k][0] - t[k][1]) < 1e-12
    assert t["het"][1] > t["het"][0] + 0.05


def test_search_agrees_with_exhaustive():
    sch, cl = _toy(N=12)
    rel = make_release(cl, layout_for(sch), sigma=5.0, seed=0)
    o = Objective(rel, sch)
    ex = exhaustive(o, 12, 4)
    ls = local_search(o, 12, 4, restarts=10)
    sa = simulated_annealing(o, 12, 4, seed=0, levels=40)
    assert abs(ls.value - ex.value) < 1e-12
    assert abs(sa.value - ex.value) < 1e-12


def test_noise_std_matches_monte_carlo():
    sch, cl = _toy(N=6, seed=3)
    lay = layout_for(sch)
    base = make_release(cl, lay, sigma=10.0, seed=0)
    W = [0, 2, 4]
    pred = Objective(base, sch, use_exact=True).noise_std(W, at=torch.as_tensor(base.exact))
    vals = [Objective(make_release(cl, lay, 10.0, seed=s, keep_exact=False), sch)([W])[0]
            for s in range(1, 300)]
    assert 0.7 < np.std(vals) / pred < 1.4
