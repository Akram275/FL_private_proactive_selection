import numpy as np
import pytest

from fedsel import baselines as B
from fedsel.data import ClientData, TaskData
from fedsel.domains import TaskSchema
from fedsel.fl.train import FLConfig, run_fl


def _td(minority_rule=True, n=3000, seed=0, biased=("A", "B", "C")):
    """Three clients. In the minority sex group (10%) of the `biased` clients, the label follows the
    opposite rule, so a model trained on the majority has a lower TPR on that group."""
    rng = np.random.default_rng(seed)
    sch = TaskSchema("toy", ["SEX", "DIS"], sensitive=["SEX"])
    tr, te = {}, {}
    for s in ["A", "B", "C"]:
        for part in (tr, te):
            sex = np.where(rng.random(n) < 0.1, 2, 1)
            dis = rng.integers(1, 3, n)
            flip = minority_rule and s in biased
            y = np.where(sex == 1, dis == 1, dis == 2 if flip else dis == 1).astype(int)
            raw = np.stack([sex, dis], 1).astype(float)
            part[s] = ClientData(raw, y, np.stack([sex - 1, dis - 1, y], 1))
    return TaskData(sch, tr, te)


def test_divfl_picks_one_client_per_cluster():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 0], [0, 10]], float)
    g = np.concatenate([c + 0.1 * rng.standard_normal((5, 2)) for c in centers])
    S = B.select_divfl(g, 3)
    assert sorted(set(S // 5)) == [0, 1, 2]


def test_grad_alignment_prefers_aligned_clients():
    g = np.array([[1, 0], [0.9, 0.1], [0.2, -0.1], [0.5, 1.0]], float)   # mean (0.65, 0.25)
    assert list(B.select_grad_alignment(g, np.ones(4), 2)) == [0, 1]


def test_dp_gradients_noise_scale():
    td = _td()
    cfg = FLConfig()
    exact = B.dp_gradients(td, list(td.train), cfg, float("inf"), 1e-5, seed=1)
    assert exact["sigma"] == 0
    noisy = [B.dp_gradients(td, list(td.train), cfg, 1.0, 1e-5, seed=s) for s in range(1, 4)]
    err = np.concatenate([(r["g"] - exact["g"]) * r["n"][:, None] for r in noisy])
    # the noise on the clipped sum has std sigma in every coordinate
    assert abs(err.std() / noisy[0]["sigma"] - 1) < 0.05


def test_fedbary_and_gtg_return_k_clients():
    td = _td()
    w, d = B.select_fedbary(td, list(td.train), 2)
    assert len(w) == 2 and np.all(d >= 0)
    w, sv = B.select_gtg(td, list(td.train), 2, FLConfig(local_steps=5), rounds=2, perms=6)
    assert len(w) == 2 and np.isfinite(sv).all()


def test_fedfb_upweights_the_group_with_higher_loss():
    td = _td()
    r = run_fl(td, ["A", "B", "C"], FLConfig(rounds=10, local_steps=5, eval_every=10, fair="fedfb"), seed=0)
    lam = dict(zip(r["fair_state"]["groups"], r["fair_state"]["lambda"]))
    assert lam[1] > 1 > lam[0]          # code 1 = minority sex group, whose positives are misclassified


def test_fairfed_downweights_the_deviating_client():
    td = _td(biased=("C",))             # only client C holds the minority rule
    r = run_fl(td, ["A", "B", "C"], FLConfig(rounds=10, local_steps=5, eval_every=10, fair="fairfed"), seed=0)
    om = r["fair_state"]["omega"]
    assert om[2] < om[0] and om[2] < om[1]


def test_fair_rejects_dp_sgd():
    with pytest.raises(ValueError):
        run_fl(_td(), ["A"], FLConfig(rounds=1, fair="fedfb", dp_noise=1.0), seed=0)
