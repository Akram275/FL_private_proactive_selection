import numpy as np
from fedsel.domains import TaskSchema
from fedsel.data import ClientData, TaskData
from fedsel.fl.train import FLConfig, run_fl


def _td():
    rng = np.random.default_rng(0)
    sch = TaskSchema("toy", ["SEX", "DIS"], sensitive=["SEX"])
    tr, te = {}, {}
    for s in ["A", "B", "C"]:
        for part in (tr, te):
            n = 2000
            sex, dis = rng.integers(1, 3, n), rng.integers(1, 3, n)
            y = ((dis == 1) ^ (rng.random(n) < 0.1)).astype(int)
            raw = np.stack([sex, dis], 1).astype(float)
            codes = np.stack([sex - 1, dis - 1, y], 1)
            part[s] = ClientData(raw, y, codes)
    return TaskData(sch, tr, te)


def test_all_algorithms_learn_and_are_reproducible():
    td = _td()
    for alg in ["fedavg", "fedprox", "scaffold", "fedadam"]:
        cfg = FLConfig(algorithm=alg, rounds=10, local_steps=10, eval_every=5,
                       server_lr=0.05 if alg == "fedadam" else 1.0)
        r1 = run_fl(td, ["A", "B", "C"], cfg, seed=1)
        r2 = run_fl(td, ["A", "B", "C"], cfg, seed=1)
        assert r1["final"]["acc"] > 0.85, alg
        assert r1["final"] == r2["final"]


def test_dp_sgd_and_selectors_run():
    td = _td()
    r = run_fl(td, ["A", "B", "C"], FLConfig(rounds=3, local_steps=3, dp_noise=1.0), seed=0)
    assert 0 <= r["final"]["acc"] <= 1
    for sel in ["uniform", "ucb", "threshold", "fedsampling"]:
        r = run_fl(td, ["A", "B", "C"], FLConfig(rounds=3, local_steps=3, selector=sel, per_round=2), seed=0)
        assert sum(r["participation"]) >= 3
