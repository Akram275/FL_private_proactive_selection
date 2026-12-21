import numpy as np
import pytest

from fedsel.data import ClientData, TaskData
from fedsel.domains import TaskSchema
from fedsel.fl.train import FLConfig, run_fl


def _imbalanced(n=4000, seed=0):
    """P(y=1 | DIS=2) = 0.3 and P(y=1 | DIS=1) = 0.02: the unweighted Bayes rule predicts 0 everywhere,
    the class-balanced one predicts 1 when DIS=2."""
    rng = np.random.default_rng(seed)
    sch = TaskSchema("toy", ["SEX", "DIS"], sensitive=["SEX"])
    tr, te = {}, {}
    for s in ["A", "B"]:
        for part in (tr, te):
            sex = rng.integers(1, 3, n)
            dis = rng.integers(1, 3, n)
            y = (rng.random(n) < np.where(dis == 2, 0.3, 0.02)).astype(int)
            part[s] = ClientData(np.stack([sex, dis], 1).astype(float), y, np.stack([sex - 1, dis - 1, y], 1))
    return TaskData(sch, tr, te)


@pytest.mark.parametrize("dp", [None, 0.5])
def test_balanced_loss_moves_the_threshold(dp):
    td = _imbalanced()
    kw = dict(rounds=20, local_steps=10, eval_every=20, dp_noise=dp)
    plain = run_fl(td, ["A", "B"], FLConfig(**kw), seed=0)["final"]
    bal = run_fl(td, ["A", "B"], FLConfig(class_weight="balanced", **kw), seed=0)["final"]
    assert plain["bal_acc"] < 0.55 < bal["bal_acc"]
    assert abs(plain["auc"] - bal["auc"]) < 0.05        # the ranking is the same, only the threshold moves


def test_unknown_class_weight_rejected():
    with pytest.raises(ValueError):
        run_fl(_imbalanced(n=100), ["A"], FLConfig(rounds=1, class_weight="inverse"), seed=0)
