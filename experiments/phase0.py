"""Phase 0 (PLAN.md): does proactive selection beat the right baselines?

Arms (all trained with the same FL recipe, evaluated on the same held-out splits):
  pfl        federation minimising the noisy objective (eps, release seed)
  pfl_exact  federation minimising the exact objective (eps = inf oracle)
  pfl_nohet  objective without the heterogeneity term
  random     R uniformly random size-k federations
  size_match random federations whose total size is within 10% of the pfl federation's
  top_size   the k largest clients
  all        every client (no selection, k = N)
and the 2x2 {random, pfl} x {fedavg, reactive} where reactive in {fedprox, scaffold,
ucb, fedsampling, threshold}. Writes one JSON line per run.
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.data import load_task, STATES
from fedsel.tables import layout_for, make_release
from fedsel.objective import Objective, Weights
from fedsel.search import local_search
from fedsel.fl.train import FLConfig, run_fl
from fedsel import dp

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="ACSIncome")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--release_seeds", type=int, default=5)
ap.add_argument("--train_seeds", type=int, default=3)
ap.add_argument("--n_random", type=int, default=50)
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--arch", default="mlp")
ap.add_argument("--domain", default="coarse")
ap.add_argument("--pairs", default="all")
ap.add_argument("--reactive", nargs="*", default=["fedprox", "scaffold", "ucb", "fedsampling", "threshold"])
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", default="results/phase0_v2")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
outf = os.path.join(a.out, f"{a.task}_k{a.k}_eps{a.eps}.jsonl")
done = set()
if os.path.exists(outf):
    for l in open(outf):
        r = json.loads(l); done.add(r["run_id"])

td = load_task(a.task, domain=a.domain); sch = td.schema
codes = {s: d.codes for s, d in td.train.items()}
sizes = np.array([len(td.train[s].y) for s in STATES])
lay = layout_for(sch, a.pairs)
sigma = dp.calibrate_sigma(a.eps, a.delta, lay.M)

arms = []   # (arm, federation indices, release_seed, objective info)
ref = make_release(codes, lay, 1.0, seed=0)
ex_obj = Objective(ref, sch, use_exact=True)   # frozen objective (defaults)
w_ex = local_search(ex_obj, 50, a.k, seed=0, restarts=20).best
arms.append(("pfl_exact", w_ex, 0))
for rs in range(1, a.release_seeds + 1):
    rel = make_release(codes, lay, sigma, seed=rs, keep_exact=False)
    w = local_search(Objective(rel, sch), 50, a.k, seed=rs, restarts=20).best
    arms.append(("pfl", w, rs))
    w2 = local_search(Objective(rel, sch, Weights(het=0)), 50, a.k, seed=rs, restarts=20).best
    arms.append(("pfl_nohet", w2, rs))
rng = np.random.default_rng(12345)
for i in range(a.n_random):
    arms.append(("random", np.sort(rng.choice(50, a.k, replace=False)), i))
target = np.median([sizes[w].sum() for arm, w, _ in arms if arm == "pfl"])
cnt, tries = 0, 0
while cnt < 20 and tries < 200000:
    w = np.sort(rng.choice(50, a.k, replace=False)); tries += 1
    if abs(sizes[w].sum() - target) <= 0.1 * target:
        arms.append(("size_match", w, cnt)); cnt += 1
arms.append(("top_size", np.sort(np.argsort(-sizes)[:a.k]), 0))
arms.append(("all", np.arange(50), 0))

def fl_variants(arm):
    v = [("fedavg", {})]
    if arm in ("pfl", "random"):
        for r in a.reactive:
            if r in ("fedprox", "scaffold"):
                v.append((r, {"algorithm": r}))
            else:   # per-round participation strategies at the same per-round budget
                v.append((r, {"selector": r, "per_round": max(2, a.k // 2)}))
    return v

for arm, w, rs in arms:
    fed = [STATES[i] for i in w]
    terms = {k: float(v[0]) for k, v in ex_obj.terms(w).items()} if len(w) == a.k else {}
    for vname, extra in fl_variants(arm):
        if arm == "random" and rs >= 20 and vname != "fedavg":
            continue   # reactive variants on the first 20 random federations only
        for ts in range(a.train_seeds):
            run_id = f"{arm}|{rs}|{vname}|{ts}|{'-'.join(fed)}"
            if run_id in done:
                continue
            cfg = FLConfig(arch=a.arch, rounds=a.rounds, device=a.device, **extra)
            res = run_fl(td, fed, cfg, seed=1000 * ts + rs)
            rec = dict(run_id=run_id, task=a.task, k=a.k, eps=a.eps, sigma=sigma, M=lay.M,
                       arm=arm, release_seed=rs, fl=vname, train_seed=ts, federation=fed,
                       n_train=int(sizes[w].sum()), exact_terms=terms, **{f"final_{k}": v for k, v in res["final"].items()},
                       history=res["history"], per_state_acc=res["per_state_acc"], seconds=res["seconds"])
            with open(outf, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(arm, rs, vname, ts, fed, round(res["final"]["acc"], 4), round(res["seconds"], 1), flush=True)
