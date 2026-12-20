"""ACS (folktables) loading, fixed per-state train/test splits, and model encoding.

* Clients are U.S. states. Every state's data is split once into train/test with a
  split seed that is independent of the experiment seed, so that every method,
  seed and federation is evaluated on the same held-out records (CODE_REVIEW B2).
* Clients compute their contingency tables on their *train* part only.
* The model sees exactly the released variables (CODE_REVIEW E5): one-hot codes of
  the public domains plus a few publicly scaled numerical columns.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .domains import TaskSchema, task_schema

STATES = ['AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA',
          'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD',
          'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ',
          'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC',
          'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY']

DEFAULT_ROOT = os.environ.get("FEDSEL_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))


@dataclass
class ClientData:
    raw: np.ndarray        # [n, F] raw folktables feature values (schema.features order)
    y: np.ndarray          # [n] int labels
    codes: np.ndarray      # [n, V] public-domain codes (features + label)


@dataclass
class TaskData:
    schema: TaskSchema
    train: Dict[str, ClientData]
    test: Dict[str, ClientData]

    def sizes(self) -> Dict[str, int]:
        return {s: len(d.y) for s, d in self.train.items()}


def _cache_path(root: str, task: str, year: str) -> str:
    d = os.path.join(root, "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{task}_{year}.npz")


def _load_raw(task: str, year: str, root: str, states: List[str]):
    """Raw folktables arrays for all states, cached as one npz per (task, year)."""
    path = _cache_path(root, task, year)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if list(z["states"]) == list(states):
            return z["X"], z["y"], z["st"], [str(f) for f in z["features"]]
    import folktables
    from folktables import ACSDataSource
    prob = getattr(folktables, task)
    src = ACSDataSource(survey_year=year, horizon="1-Year", survey="person", root_dir=root)
    Xs, ys, sts = [], [], []
    for i, s in enumerate(states):
        df = src.get_data(states=[s], download=False)
        X, y, _ = prob.df_to_numpy(df)
        Xs.append(X.astype(np.float64)); ys.append(y.astype(np.int64)); sts.append(np.full(len(y), i))
    X, y, st = np.concatenate(Xs), np.concatenate(ys), np.concatenate(sts)
    feats = list(prob.features)
    np.savez(path, X=X, y=y, st=st, features=np.array(feats), states=np.array(states))
    return X, y, st, feats


def load_task(task: str, year: str = "2018", root: str = DEFAULT_ROOT,
              states: Optional[List[str]] = None, test_frac: float = 0.2,
              split_seed: int = 0, sensitive: Optional[List[str]] = None,
              domain: str = "coarse") -> TaskData:
    states = states or STATES
    schema = task_schema(task, sensitive, domain)
    X, y, st, feats = _load_raw(task, year, root, STATES)
    cols = [feats.index(f) for f in schema.features]
    rng = np.random.default_rng(split_seed)
    train, test = {}, {}
    for i, s in enumerate(STATES):
        if s not in states:
            continue
        idx = np.flatnonzero(st == i)
        perm = rng.permutation(idx)   # drawn for every state so splits do not depend on `states`
        n_test = int(round(test_frac * len(idx)))
        for part, sel in (("test", perm[:n_test]), ("train", perm[n_test:])):
            raw = X[sel][:, cols]
            yy = y[sel].astype(np.int64)
            frame = {f: raw[:, j] for j, f in enumerate(schema.features)}
            frame["label"] = yy.astype(float)
            codes = np.stack([schema.specs[v].encode(frame[v]) for v in schema.variables], axis=1)
            (train if part == "train" else test)[s] = ClientData(raw, yy, codes)
    return TaskData(schema, train, test)


# ---------------------------------------------------------------------------
# Model inputs
# ---------------------------------------------------------------------------

def model_dim(schema: TaskSchema) -> int:
    sp = schema.specs
    return sum(sp[f].size for f in schema.features) + sum(1 for f in schema.features if sp[f].numeric)


def model_inputs(schema: TaskSchema, cd: ClientData) -> np.ndarray:
    """One-hot public codes + publicly scaled numerical columns (float32 [n, model_dim])."""
    n = len(cd.y)
    blocks = []
    for j, f in enumerate(schema.features):
        size = schema.specs[f].size
        oh = np.zeros((n, size), dtype=np.float32)
        oh[np.arange(n), cd.codes[:, j]] = 1.0
        blocks.append(oh)
    for j, f in enumerate(schema.features):
        v = schema.specs[f]
        if v.numeric:
            x = cd.raw[:, j].astype(np.float32)
            x = np.where(x < v.lower, 0.0, x) / v.scale
            blocks.append(np.clip(x, -5, 5)[:, None])
    return np.concatenate(blocks, axis=1)
