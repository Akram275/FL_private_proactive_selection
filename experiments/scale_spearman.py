"""Rank agreement between the noisy and the exact PFL for pools of thousands of small clients (RQ6).

    python experiments/scale_spearman.py --dataset acs_puma:ACSIncome --k 50
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.datasets import load_dataset
from fedsel.tables import layout_for, make_release
from fedsel.objective import Objective
from fedsel import dp

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="acs_puma:ACSIncome")
ap.add_argument("--k", type=int, default=50)
ap.add_argument("--eps", type=float, nargs="+", default=[1.0, 4.0, 16.0])
ap.add_argument("--n_fed", type=int, default=2000)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", default="results/rev/scale")
a = ap.parse_args()
torch.set_num_threads(a.threads)
td = load_dataset(a.dataset)["task"]
sch = td.schema
clients = list(td.train)
codes = {c: td.train[c].codes for c in clients}
lay = layout_for(sch, "all")
N = len(clients)
rng = np.random.default_rng(0)
S = np.stack([np.sort(rng.choice(N, a.k, replace=False)) for _ in range(a.n_fed)])
ref = make_release(codes, lay, 1.0, seed=0)
kw = dict(het_norm="entropy", rep_dir="reverse", dtype=torch.float32)
ex = Objective(ref, sch, use_exact=True, **kw)(S, batch=256)
res = {"dataset": a.dataset, "N": N, "k": a.k, "median_client": float(np.median([len(td.train[c].y) for c in clients]))}
for e in a.eps:
    sig = dp.calibrate_sigma(e, 1e-5, lay.M)
    rho = [spearmanr(ex, Objective(make_release(codes, lay, sig, seed=s, keep_exact=False), sch, **kw)(S, batch=256))[0]
           for s in range(1, a.seeds + 1)]
    res[f"spearman_eps{e:g}"] = float(np.mean(rho))
    print(e, round(float(np.mean(rho)), 3), flush=True)
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "spearman.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
