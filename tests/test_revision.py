"""Tests of the revision additions: FADE weights, the label-count baseline, the new partitions, the sampled search."""
import numpy as np
import pytest

from fedsel.baselines import LabelCoverage
from fedsel.fl.train import _fade_weights
from fedsel.partition import make_partition, apply_label_bias
from fedsel.search import local_search, local_search_sampled


def test_fade_weights_cancel_signed_gaps():
    f = np.array([0.2, -0.2, 0.1])
    w0 = np.array([0.6, 0.2, 0.2])
    w = _fade_weights(f, w0, lam=1e-4)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    assert abs(w @ f) < abs(w0 @ f) / 10          # the weighted gap is (almost) cancelled


def test_label_coverage_prefers_population_mix():
    rng = np.random.default_rng(0)
    ys = [np.zeros(100, int)] * 3 + [np.ones(100, int)] * 3 + [rng.integers(2, size=100) for _ in range(4)]
    obj = LabelCoverage(ys, 2, eps=1.0, delta=1e-5, seed=1, exact=True)
    pure = obj(np.array([[0, 1]]))[0]               # two all-negative clients
    mixed = obj(np.array([[0, 3]]))[0]              # one negative, one positive client
    assert mixed < pure


def test_grouplabel_partition_varies_dependence():
    rng = np.random.default_rng(0)
    n = 20000
    s = rng.integers(2, size=n)
    y = rng.integers(2, size=n)
    codes = np.stack([s, y], 1)
    parts = make_partition("grouplabel:S:0.3", y, codes, ["S", "label"], 20, np.random.default_rng(1))
    assert sum(len(p) for p in parts) <= n
    corr = [np.corrcoef(s[p], y[p])[0, 1] for p in parts]
    assert np.nanstd(corr) > 0.1                    # clients differ in how y depends on S (nan: a constant column)


def test_label_bias_only_in_last_clients():
    rng = np.random.default_rng(0)
    n = 10000
    s = rng.integers(2, size=n)
    y = rng.integers(2, size=n)
    codes = np.stack([s, y], 1)
    spec = "biased:3:S:1:1.0"
    parts = make_partition(spec, y, codes, ["S", "label"], 10, np.random.default_rng(2))
    y2 = apply_label_bias(spec, parts, y, codes, ["S", "label"], np.random.default_rng(3))
    for i, p in enumerate(parts):
        flipped = (y[p] != y2[p])
        if i < 7:
            assert not flipped.any()
        else:
            assert (y2[p][s[p] == 1] == 0).all()


def test_sampled_local_search_reaches_a_local_optimum():
    rng = np.random.default_rng(0)
    v = rng.normal(size=40)
    obj = lambda S: v[S].sum(1)                   # optimum: the k smallest values
    r = local_search_sampled(obj, 40, 5, seed=0, restarts=2, batch=16)
    assert set(r.best) == set(np.argsort(v)[:5])
    assert set(local_search(obj, 40, 5, seed=0, restarts=2).best) == set(r.best)
