"""Selection regret of the noisy objective, measured under the exact objective.

For each (eps, release seed, objective variant): select W_hat by local search on the
noisy objective, evaluate PFL_exact(W_hat) - PFL_exact(W*), and normalise by the std of
PFL_exact over random federations. Writes results/regret_<task>.csv.
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.data import load_task, STATES
from fedsel.tables import layout_for, make_release
from fedsel.objective import Objective, Weights
from fedsel.search import local_search
from fedsel import dp

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="ACSIncome")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4, 8])
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--domain", default="coarse")
ap.add_argument("--pairs", default="all")
ap.add_argument("--threads", type=int, default=32)
ap.add_argument("--out", default="results")
ap.add_argument("--het_norm", default="entropy", choices=["entropy", "none"])
ap.add_argument("--rep_dir", default="reverse", choices=["reverse", "forward"])
a = ap.parse_args()
torch.set_num_threads(a.threads)
td = load_task(a.task, domain=a.domain); sch = td.schema
codes = {s: d.codes for s, d in td.train.items()}
lay = layout_for(sch, a.pairs)
variants = {"full": Weights(), "no_het": Weights(het=0), "het_only": Weights(0, 0, 0, 0, 1, 0)}
rng = np.random.default_rng(0)
rand = np.stack([np.sort(rng.choice(50, a.k, replace=False)) for _ in range(2000)])
rows = []
ref = make_release(codes, lay, 1.0, seed=0)          # exact tables are seed-independent
for vname, w in variants.items():
    ex = Objective(ref, sch, w, use_exact=True, het_norm=a.het_norm, rep_dir=a.rep_dir)
    opt = local_search(ex, 50, a.k, seed=0, restarts=20)
    spread = float(np.std(ex(rand)))
    for eps in a.eps:
        sigma = dp.calibrate_sigma(eps, 1e-5, lay.M)
        for seed in range(1, a.seeds + 1):
            rel = make_release(codes, lay, sigma, seed=seed)
            for ce in ["plugin", "boot"]:
                if vname == "no_het" and ce == "boot":
                    continue
                no = Objective(rel, sch, w, client_entropy=ce, het_norm=a.het_norm, rep_dir=a.rep_dir)
                r = local_search(no, 50, a.k, seed=seed, restarts=10)
                val = float(ex(r.best[None])[0])
                rows.append(dict(task=a.task, variant=vname, client_entropy=ce, eps=eps, seed=seed,
                                 sigma=sigma, M=lay.M, regret=val - opt.value,
                                 regret_norm=(val - opt.value) / spread,
                                 overlap=len(set(r.best) & set(opt.best)),
                                 selected=" ".join(STATES[i] for i in r.best),
                                 optimum=" ".join(STATES[i] for i in opt.best)))
                print(rows[-1], flush=True)
os.makedirs(a.out, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, f"regret_{a.task}_{a.domain}_{a.pairs}_het-{a.het_norm}_rep-{a.rep_dir}.csv"), index=False)
