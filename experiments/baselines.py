"""Selection baselines (fedsel.baselines) and fairness-aware training, for any dataset and regime.

Mode `select` (default): for one dataset and one regime (same loading, partition seed and file
naming as experiments/heterogeneity.py, so that the arms land next to the PFL arms), select k
clients with every baseline and train the federation with FedAvg:
  grad_dp, divfl_dp  one DP gradient release per release seed (same (eps, delta) as the PFL release)
  fedbary            one federation (no DP)
  gtg                one federation (oracle, no DP)
Selection time is stored with every record (cost table).

Mode `fair`: retrain federations that already exist in the output file (arms given by --fair_arms,
e.g. pfl_cov,random) with FairFed and FedFB, as further columns of the selection x training table.

    python experiments/baselines.py --dataset acs:ACSIncome --regime label:0.5 --out results/heterogeneity_v2
    python experiments/baselines.py --dataset acs:ACSIncome --regime natural --out results/baselines_natural \
        --train_seeds 3
    python experiments/baselines.py --mode fair --fair_arms pfl_cov,random --dataset ... --out ...
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.datasets import load_dataset
from fedsel.data import pooled, from_partition
from fedsel.partition import make_partition, heterogeneity_stats
from fedsel.fl.train import FLConfig, run_fl
from fedsel import baselines as B

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="select", choices=["select", "fair"])
ap.add_argument("--dataset", default="acs:ACSIncome")
ap.add_argument("--regime", default="label:0.5")
ap.add_argument("--N", type=int, default=50)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--methods", default="grad_dp,divfl_dp,fedbary,gtg")
ap.add_argument("--release_seeds", type=int, default=3)
ap.add_argument("--train_seeds", type=int, default=2)
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--gtg_rounds", type=int, default=5)
ap.add_argument("--gtg_perms", type=int, default=50)
ap.add_argument("--fair_arms", default="pfl_cov,random")
ap.add_argument("--fair_algos", default="fairfed,fedfb")
ap.add_argument("--source", default=None, help="fair mode: file holding the federations (default: the output file)")
ap.add_argument("--max_random", type=int, default=20, help="fair mode: random federations with release_seed < this")
ap.add_argument("--class_weight", default=None, help="training loss of the selected federations (e.g. balanced); "
                "the selection itself (gradients, GTG valuation) always uses the plain loss")
ap.add_argument("--partition_seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--device", default="cpu", help="training device (all arms train on the same device)")
ap.add_argument("--select_device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="results/heterogeneity_v2")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
tag = f"{a.dataset.replace(':', '-')}_{a.regime.replace(':', '-')}_N{a.N}_k{a.k}_eps{a.eps}"
outf = os.path.join(a.out, tag + ".jsonl")
lock = outf + f".{a.mode}.lock"
try:
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
except FileExistsError:
    print(f"{tag}: {a.mode} locked by another runner, skipping", flush=True)
    raise SystemExit(0)
done = {json.loads(l)["run_id"] for l in open(outf)} if os.path.exists(outf) else set()

ds = load_dataset(a.dataset)
td0, defaults = ds["task"], ds["fl"]
sch = td0.schema
if a.regime == "natural":
    td, m_out = td0, 0
else:
    tr, te = pooled(td0)
    parts = make_partition(a.regime, tr.y, tr.codes, sch.variables, a.N, np.random.default_rng(a.partition_seed))
    td = from_partition(sch, tr, parts, te)
    m_out = int(a.regime.split(":")[1]) if a.regime.startswith("outliers") else 0
clients = list(td.train)
N = len(clients)
y_all = np.concatenate([td.train[c].y for c in clients])
offs = np.cumsum([0] + [len(td.train[c].y) for c in clients])
sizes = np.diff(offs)
outlier_ids = set(range(N - m_out, N))


def fed_stats(w):
    parts_ = [np.arange(offs[i], offs[i + 1]) for i in w]
    st = heterogeneity_stats(parts_, y_all) if len(w) > 1 else {}
    return {"I_C_Y": st.get("I_C_Y"), "n_train": int(sizes[list(w)].sum()),
            "n_outliers": len(outlier_ids & set(int(i) for i in w))}


fl_kw = dict(defaults)
base_cfg = FLConfig(rounds=a.rounds, device=a.select_device, **fl_kw)   # used by the selection only
runs = []   # (arm, federation indices, release seed, fl variant, extra FLConfig kwargs, info)
if a.mode == "select":
    meth = a.methods.split(",")
    if "grad_dp" in meth or "divfl_dp" in meth:
        for rs in range(1, a.release_seeds + 1):
            t0 = time.time()
            rel = B.dp_gradients(td, clients, base_cfg, a.eps, a.delta, clip=a.clip, seed=rs)
            t_rel = time.time() - t0
            if "grad_dp" in meth:
                t0 = time.time(); w = B.select_grad_alignment(rel["g"], rel["n"], a.k)
                runs.append(("grad_dp", w, rs, "fedavg", {}, {"select_s": time.time() - t0 + t_rel}))
            if "divfl_dp" in meth:
                t0 = time.time(); w = B.select_divfl(rel["g"], a.k)
                runs.append(("divfl_dp", w, rs, "fedavg", {}, {"select_s": time.time() - t0 + t_rel}))
    if "fedbary" in meth:
        t0 = time.time(); w, _ = B.select_fedbary(td, clients, a.k, seed=0, device=a.select_device)
        runs.append(("fedbary", w, 0, "fedavg", {}, {"select_s": time.time() - t0}))
    if "gtg" in meth:
        t0 = time.time()
        w, _ = B.select_gtg(td, clients, a.k, base_cfg, rounds=a.gtg_rounds, perms=a.gtg_perms, seed=0)
        runs.append(("gtg", w, 0, "fedavg", {}, {"select_s": time.time() - t0}))
    for arm, w, rs, *_ in runs:
        print("selected", arm, rs, [clients[i] for i in w], flush=True)
else:
    src = a.source or outf
    if not os.path.exists(src):
        raise SystemExit(f"{src} does not exist: run the selection arms first")
    feds = {}
    for l in open(src):
        r = json.loads(l)
        if r["arm"] == "random" and r["release_seed"] >= a.max_random:
            continue
        if r["arm"] in a.fair_arms.split(",") and r.get("fl", "fedavg") == "fedavg":
            feds[(r["arm"], r["release_seed"], tuple(r["federation"]))] = r
    idx = {c: i for i, c in enumerate(clients)}
    for (arm, rs, fed), r in sorted(feds.items()):
        for algo in a.fair_algos.split(","):
            runs.append((arm, np.array([idx[c] for c in fed]), rs, algo, {"fair": algo}, {}))

eval_states = list(td.test)
for arm, w, rs, vname, extra, info in runs:
    fed = [clients[i] for i in w]
    for ts in range(a.train_seeds):
        run_id = f"{arm}|{rs}|{ts}|{'-'.join(fed)}" if vname == "fedavg" else f"{arm}|{rs}|{vname}|{ts}|{'-'.join(fed)}"
        if run_id in done:
            continue
        cfg = FLConfig(rounds=a.rounds, device=a.device, class_weight=a.class_weight, **fl_kw, **extra)
        res = run_fl(td, fed, cfg, seed=1000 * ts + rs, eval_states=eval_states)
        rec = dict(run_id=run_id, dataset=a.dataset, regime=a.regime, N=N, k=a.k, eps=a.eps, arm=arm,
                   class_weight=a.class_weight,
                   fl=vname, release_seed=rs, train_seed=ts, federation=fed, **fed_stats(w), **info,
                   **{f"final_{key}": v for key, v in res["final"].items()},
                   history=res["history"], seconds=res["seconds"])
        if "per_state_acc" in res:
            rec["per_state_acc"] = res["per_state_acc"]
        with open(outf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(arm, vname, rs, ts, fed if len(fed) <= 10 else f"{len(fed)} clients",
              round(res["final"]["acc"], 4), round(res["seconds"], 1), flush=True)
os.remove(lock)
