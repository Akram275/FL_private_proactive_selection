"""RQ5: selection under controlled heterogeneity, for any dataset of fedsel.datasets.

For one dataset and one regime (fedsel.partition), the pooled training data is split into
N clients, every client releases its tables, and the following federations of size k
are trained with FedAvg and evaluated on the pooled test set:
  pfl, pfl_nohet  (noisy objective, one per release seed)
  pfl_exact       (eps = inf)
  random          (n_random uniform federations)
  size_match      (random federations within 10% of the pfl federation's size; quantity regimes)
  all             (every client, k = N)
Each record also stores the label heterogeneity I(C;Y) of the federation and, for the
outliers regimes, how many outlier clients it contains.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.datasets import load_dataset
from fedsel.data import pooled, from_partition
from fedsel.partition import make_partition, heterogeneity_stats
from fedsel.tables import layout_for, make_release
from fedsel.objective import Objective, Weights
from fedsel.search import local_search
from fedsel.fl.train import FLConfig, run_fl
from fedsel import dp

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="acs:ACSIncome")
ap.add_argument("--regime", default="label:0.5", help="'natural' keeps the dataset's own clients")
ap.add_argument("--N", type=int, default=50)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--pairs", default="all")
ap.add_argument("--release_seeds", type=int, default=3)
ap.add_argument("--train_seeds", type=int, default=2)
ap.add_argument("--n_random", type=int, default=20)
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--arch", default=None)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--no_all", action="store_true")
ap.add_argument("--partition_seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/heterogeneity")
ap.add_argument("--only", default=None,
                help="comma list of term ablations of the final objective, e.g. het,rep: runs only the arms "
                     "pfl_cov_no<term> (noisy, all release seeds), appended to the regime file under its own lock")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
tag = f"{a.dataset.replace(':', '-')}_{a.regime.replace(':', '-')}_N{a.N}_k{a.k}_eps{a.eps}"
outf = os.path.join(a.out, tag + ".jsonl")
lock = outf + (f".{a.only.replace(',', '-')}.lock" if a.only else ".lock")   # one runner per regime: parallel sweeps skip a regime another runner owns
try:
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
except FileExistsError:
    print(f"{tag}: locked by another runner, skipping", flush=True)
    raise SystemExit(0)
done = set()
if os.path.exists(outf):
    done = {json.loads(l)["run_id"] for l in open(outf)}

ds = load_dataset(a.dataset)
td0, defaults = ds["task"], ds["fl"]
sch = td0.schema
if a.regime == "natural":
    td = td0
    m_out = 0
else:
    tr, te = pooled(td0)
    parts = make_partition(a.regime, tr.y, tr.codes, sch.variables, a.N,
                           np.random.default_rng(a.partition_seed))
    td = from_partition(sch, tr, parts, te)
    m_out = int(a.regime.split(":")[1]) if a.regime.startswith("outliers") else 0
clients = list(td.train)
N = len(clients)
y_all = np.concatenate([td.train[c].y for c in clients])
offs = np.cumsum([0] + [len(td.train[c].y) for c in clients])
sizes = np.diff(offs)
outlier_ids = set(range(N - m_out, N))

def fed_stats(w):
    parts = [np.arange(offs[i], offs[i + 1]) for i in w]
    st = heterogeneity_stats([p - 0 for p in parts], y_all) if len(w) > 1 else {}
    return {"I_C_Y": st.get("I_C_Y"), "n_train": int(sizes[list(w)].sum()),
            "n_outliers": len(outlier_ids & set(int(i) for i in w))}

codes = {c: td.train[c].codes for c in clients}
lay = layout_for(sch, a.pairs)
sigma = dp.calibrate_sigma(a.eps, a.delta, lay.M)
ref = make_release(codes, lay, 1.0, seed=0)
ex = Objective(ref, sch, use_exact=True, het_norm="none")
ex_hn = Objective(ref, sch, use_exact=True, het_norm="entropy", rep_dir="forward")
ex_cov = Objective(ref, sch, use_exact=True, het_norm="entropy", rep_dir="reverse")

if a.only:
    arms = []
    for rs in range(1, a.release_seeds + 1):
        rel = make_release(codes, lay, sigma, seed=rs, keep_exact=False)
        for t in a.only.split(","):
            assert t in ("rel", "red", "dir", "prx", "het", "rep"), t
            obj = Objective(rel, sch, Weights(**{t: 0.0}), het_norm="entropy", rep_dir="reverse")
            arms.append((f"pfl_cov_no{t}", local_search(obj, N, a.k, seed=rs, restarts=20).best, rs))
else:
  arms = [("pfl_exact", local_search(ex, N, a.k, seed=0, restarts=20).best, 0),
          ("pfl_hn_exact", local_search(ex_hn, N, a.k, seed=0, restarts=20).best, 0),
          ("pfl_cov_exact", local_search(ex_cov, N, a.k, seed=0, restarts=20).best, 0)]
  for rs in range(1, a.release_seeds + 1):
      rel = make_release(codes, lay, sigma, seed=rs, keep_exact=False)
      arms.append(("pfl", local_search(Objective(rel, sch, het_norm="none"), N, a.k, seed=rs, restarts=20).best, rs))
      arms.append(("pfl_hn", local_search(Objective(rel, sch, het_norm="entropy", rep_dir="forward"), N, a.k, seed=rs,
                                          restarts=20).best, rs))
      arms.append(("pfl_cov", local_search(Objective(rel, sch, het_norm="entropy", rep_dir="reverse"), N, a.k,
                                           seed=rs, restarts=20).best, rs))
      arms.append(("pfl_nohet", local_search(Objective(rel, sch, Weights(het=0), rep_dir="forward"), N, a.k, seed=rs,
                                             restarts=20).best, rs))
  rng = np.random.default_rng(12345)
  for i in range(a.n_random):
      arms.append(("random", np.sort(rng.choice(N, a.k, replace=False)), i))
  if a.regime.startswith("quantity"):
      target = np.median([sizes[w].sum() for arm, w, _ in arms if arm == "pfl"])
      cnt = 0
      for _ in range(200000):
          w = np.sort(rng.choice(N, a.k, replace=False))
          if abs(sizes[w].sum() - target) <= 0.1 * target:
              arms.append(("size_match", w, cnt)); cnt += 1
              if cnt == a.n_random:
                  break
  if not a.no_all:
      arms.append(("all", np.arange(N), 0))

fl_kw = dict(defaults)
if a.arch: fl_kw["arch"] = a.arch
if a.lr: fl_kw["lr"] = a.lr
eval_states = list(td.test)
for arm, w, rs in arms:
    fed = [clients[i] for i in w]
    terms = {k: float(v[0]) for k, v in ex.terms(w).items()} if len(w) == a.k else {}
    for ts in range(a.train_seeds):
        run_id = f"{arm}|{rs}|{ts}|{'-'.join(fed)}"
        if run_id in done:
            continue
        cfg = FLConfig(rounds=a.rounds, device=a.device, **fl_kw)
        res = run_fl(td, fed, cfg, seed=1000 * ts + rs, eval_states=eval_states)
        rec = dict(run_id=run_id, dataset=a.dataset, regime=a.regime, N=N, k=a.k, eps=a.eps,
                   sigma=sigma, M=lay.M, arm=arm, release_seed=rs, train_seed=ts,
                   federation=fed, exact_terms=terms, **fed_stats(w),
                   **{f"final_{key}": v for key, v in res["final"].items()},
                   history=res["history"], seconds=res["seconds"])
        with open(outf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(arm, rs, ts, fed if len(fed) <= 10 else f"{len(fed)} clients",
              round(res["final"]["acc"], 4), round(res["seconds"], 1), flush=True)
