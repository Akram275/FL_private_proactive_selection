"""PUMA identifier of every record of an ACS task, aligned with the cached arrays of fedsel.data.

Writes data/cache/<task>_<year>_puma.npz with `puma` (int, unique within a state) such that
record j of the cached X/y/st arrays belongs to client (st[j], puma[j]). Alignment is checked
against the cached features.

    python experiments/build_puma_cache.py --task ACSIncome
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.data import DEFAULT_ROOT, STATES, _load_raw

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="ACSIncome")
ap.add_argument("--year", default="2018")
a = ap.parse_args()
import folktables
from folktables import ACSDataSource
prob = getattr(folktables, a.task)
X, y, st, feats = _load_raw(a.task, a.year, DEFAULT_ROOT, STATES)
src = ACSDataSource(survey_year=a.year, horizon="1-Year", survey="person", root_dir=DEFAULT_ROOT)
pumas = []
for i, s in enumerate(STATES):
    df = prob._preprocess(src.get_data(states=[s], download=False))
    Xs = np.column_stack([df[f].to_numpy() for f in prob.features]).astype(np.float64)
    ref = X[st == i]
    assert Xs.shape == ref.shape and np.allclose(np.nan_to_num(Xs, nan=-9), np.nan_to_num(ref, nan=-9)), s
    pumas.append(df["PUMA"].to_numpy().astype(np.int64))
    print(s, len(Xs), len(np.unique(pumas[-1])), flush=True)
puma = np.concatenate(pumas)
out = os.path.join(DEFAULT_ROOT, "cache", f"{a.task}_{a.year}_puma.npz")
np.savez(out, puma=puma)
print("clients", len(np.unique(st * 100000 + puma)), "->", out)
