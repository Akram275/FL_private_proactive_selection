"""One driver for the selection experiments of the revision (any dataset, regime, budget and variant).

For one dataset, one regime (`natural` or a fedsel.partition spec) and one partition seed, it builds
the selected and reference federations given by --arms and trains each of them with FedAvg (or a
fairness-aware variant), appending one JSON record per training to

    <out>/<dataset>_<regime>_ps<partition seed>_N<N>_k<k>_eps<eps><tag>.jsonl

Arms (comma list):
  pfl              final objective (unit weights, normalized JSD, coverage KL), one per release seed
  pfl_exact        the same objective on the exact tables (eps = inf)
  pfl_no<t>[+<t>]  the final objective without the listed terms (rel, red, dir, prx, het, rep)
  labelcount       label-count selection (fedsel.baselines.LabelCoverage), same (eps, delta), one per release seed
  random           --n_random uniform federations
  size_match       random federations within 10% of the median size of the pfl federations
  all              every client

    python experiments/sweep.py --dataset acs:ACSIncome --regime label:0.1 --arms pfl,labelcount,random,all \\
        --class_weight balanced --out results/rev
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.datasets import load_dataset
from fedsel.data import pooled, from_partition, ClientData
from fedsel.partition import make_partition, heterogeneity_stats, apply_label_bias
from fedsel.tables import layout_for, make_release
from fedsel.objective import Objective, Weights, TERMS
from fedsel.search import local_search, local_search_sampled, exhaustive, simulated_annealing
from fedsel.baselines import LabelCoverage
from fedsel.fl.train import FLConfig, run_fl
from fedsel import dp

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="acs:ACSIncome")
ap.add_argument("--regime", default="natural")
ap.add_argument("--partition_seed", type=int, default=0)
ap.add_argument("--N", type=int, default=50)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, default=1.0, help="release budget eps_1 (inf = exact tables)")
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--pairs", default="all")
ap.add_argument("--select_dataset", default=None, help="dataset whose public codes the clients release, e.g. "
                "acs_fine:ACSIncome (same records and clients as --dataset, which the model is trained on)")
ap.add_argument("--sigma_method", default="analytic", choices=["analytic", "rdp"])
ap.add_argument("--search", default="ls", choices=["ls", "ls_sampled", "exh", "sa"])
ap.add_argument("--restarts", type=int, default=20)
ap.add_argument("--arms", default="pfl,random,all")
ap.add_argument("--release_seeds", type=int, default=3)
ap.add_argument("--train_seeds", type=int, default=2)
ap.add_argument("--n_random", type=int, default=20)
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--arch", default=None)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--class_weight", default=None)
ap.add_argument("--fair", default=None, help="fairfed | fedfb | fade: training algorithm of every arm")
ap.add_argument("--obj_device", default="cpu")
ap.add_argument("--obj_dtype", default="float64", choices=["float64", "float32"])
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--device", default="cpu", help="training device")
ap.add_argument("--tag", default="", help="suffix of the output file (variants of the same regime)")
ap.add_argument("--out", default="results/rev")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
eps_tag = "inf" if a.eps == float("inf") else a.eps
tag = (f"{a.dataset.replace(':', '-')}_{a.regime.replace(':', '-')}_ps{a.partition_seed}_N{a.N}_k{a.k}"
       f"_eps{eps_tag}{a.tag}")
outf = os.path.join(a.out, tag + ".jsonl")
lock = outf + ".lock"
try:
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
except FileExistsError:
    print(f"{tag}: locked by another runner, skipping", flush=True)
    raise SystemExit(0)
done = {json.loads(l)["run_id"] for l in open(outf)} if os.path.exists(outf) else set()

ds = load_dataset(a.dataset)
td0, defaults = ds["task"], ds["fl"]
sch = td0.schema
m_out = 0
if a.regime == "natural":
    td = td0
else:
    tr, te = pooled(td0)
    rng_p = np.random.default_rng(a.partition_seed)
    parts = make_partition(a.regime, tr.y, tr.codes, sch.variables, a.N, rng_p)
    if a.regime.startswith("biased"):
        y2 = apply_label_bias(a.regime, parts, tr.y, tr.codes, sch.variables, rng_p)
        codes2 = tr.codes.copy()
        codes2[:, sch.variables.index("label")] = y2
        tr = ClientData(tr.raw, y2, codes2, tr.x)
        m_out = int(a.regime.split(":")[1])
    td = from_partition(sch, tr, parts, te)
    if a.regime.startswith("outliers"):
        m_out = int(a.regime.split(":")[1])
clients = list(td.train)
N = len(clients)
y_all = np.concatenate([td.train[c].y for c in clients])
offs = np.cumsum([0] + [len(td.train[c].y) for c in clients])
sizes = np.diff(offs)
outlier_ids = set(range(N - m_out, N))
print(f"{tag}: N={N} clients, sizes {sizes.min()}..{sizes.max()}", flush=True)


def fed_stats(w):
    st = heterogeneity_stats([np.arange(offs[i], offs[i + 1]) for i in w], y_all) if 1 < len(w) <= 500 else {}
    return {"I_C_Y": st.get("I_C_Y"), "n_train": int(sizes[list(w)].sum()),
            "n_outliers": len(outlier_ids & set(int(i) for i in w))}


sch_sel = sch
if a.select_dataset:                     # release on other public domains, train on --dataset
    td_s0 = load_dataset(a.select_dataset)["task"]
    sch_sel = td_s0.schema
    if a.regime == "natural":
        td_s = td_s0
    else:
        assert a.regime.startswith(("label", "iid", "quantity", "classes")), "partition must not depend on the codes"
        tr_s, te_s = pooled(td_s0)
        assert np.array_equal(tr_s.y, tr.y)
        td_s = from_partition(sch_sel, tr_s, parts, te_s)
    assert list(td_s.train) == clients
    codes = {c: td_s.train[c].codes for c in clients}
else:
    codes = {c: td.train[c].codes for c in clients}
lay = layout_for(sch_sel, a.pairs)
exact_eps = a.eps == float("inf")
sigma = 0.0 if exact_eps else (dp.sigma_rdp(a.eps, a.delta, lay.M) if a.sigma_method == "rdp"
                               else dp.calibrate_sigma(a.eps, a.delta, lay.M))
dtype = torch.float64 if a.obj_dtype == "float64" else torch.float32
okw = dict(het_norm="entropy", rep_dir="reverse", device=a.obj_device, dtype=dtype)
ref = make_release(codes, lay, 1.0, seed=0)
ex = Objective(ref, sch_sel, use_exact=True, **okw)


def search(obj, seed):
    t0 = time.time()
    if a.search == "ls":
        r = local_search(obj, N, a.k, seed=seed, restarts=a.restarts)
    elif a.search == "ls_sampled":
        r = local_search_sampled(obj, N, a.k, seed=seed, restarts=a.restarts)
    elif a.search == "exh":
        r = exhaustive(obj, N, a.k)
    else:
        r = simulated_annealing(obj, N, a.k, seed=seed)
    return np.sort(r.best), {"select_s": time.time() - t0, "obj_value": float(r.value)}


arms = []
want = a.arms.split(",")
rng = np.random.default_rng(12345)
for arm in want:
    if arm == "pfl_exact":
        w, info = search(ex, 0)
        arms.append(("pfl_exact", w, 0, info))
    elif arm == "pfl" or arm.startswith("pfl_no"):
        drop = arm[len("pfl_no"):].split("+") if arm.startswith("pfl_no") else []
        assert all(t in TERMS for t in drop), arm
        for rs in range(1, a.release_seeds + 1):
            rel = ref if exact_eps else make_release(codes, lay, sigma, seed=rs, keep_exact=False)
            obj = Objective(rel, sch_sel, Weights(**{t: 0.0 for t in drop}), use_exact=exact_eps, **okw)
            w, info = search(obj, rs)
            arms.append((arm, w, rs, info))
            print("selected", arm, rs, [clients[i] for i in w] if a.k <= 10 else f"{a.k} clients", flush=True)
    elif arm == "labelcount":
        for rs in range(1, a.release_seeds + 1):
            obj = LabelCoverage([td.train[c].y for c in clients], sch.n_classes, a.eps, a.delta, seed=rs,
                                exact=exact_eps)
            w, info = search(obj, rs)
            arms.append(("labelcount", w, rs, info))
            print("selected labelcount", rs, [clients[i] for i in w] if a.k <= 10 else "", flush=True)
for arm in want:
    if arm == "random":
        for i in range(a.n_random):
            arms.append(("random", np.sort(rng.choice(N, a.k, replace=False)), i, {}))
    elif arm == "size_match":
        target = np.median([sizes[w].sum() for arm_, w, _, _ in arms if arm_ == "pfl"])
        cnt = 0
        for _ in range(500000):
            w = np.sort(rng.choice(N, a.k, replace=False))
            if abs(sizes[w].sum() - target) <= 0.1 * target:
                arms.append(("size_match", w, cnt, {})); cnt += 1
                if cnt == a.n_random:
                    break
    elif arm == "all":
        arms.append(("all", np.arange(N), 0, {}))

fl_kw = dict(defaults)
if a.arch: fl_kw["arch"] = a.arch
if a.lr: fl_kw["lr"] = a.lr
eval_states = list(td.test)
vname = a.fair or "fedavg"
for arm, w, rs, info in arms:
    fed = [clients[i] for i in w]
    terms = {key: float(v[0]) for key, v in ex.terms(w).items()} if len(w) == a.k and a.k <= 20 else {}
    for ts in range(a.train_seeds):
        run_id = f"{arm}|{rs}|{vname}|{ts}|{'-'.join(fed)}"
        if run_id in done:
            continue
        cfg = FLConfig(rounds=a.rounds, device=a.device, class_weight=a.class_weight, fair=a.fair, **fl_kw)
        res = run_fl(td, fed, cfg, seed=1000 * ts + rs, eval_states=eval_states)
        rec = dict(run_id=run_id, dataset=a.dataset, regime=a.regime, partition_seed=a.partition_seed, N=N, k=a.k,
                   eps=a.eps, sigma=sigma, M=lay.M, pairs=a.pairs, sigma_method=a.sigma_method, search=a.search,
                   class_weight=a.class_weight, fl=vname, arm=arm, release_seed=rs, train_seed=ts,
                   federation=fed, exact_terms=terms, **fed_stats(w), **info,
                   **{f"final_{key}": v for key, v in res["final"].items()},
                   history=res["history"], seconds=res["seconds"])
        if a.regime == "natural" and len(eval_states) <= 60:
            rec["per_state_bal_acc"] = res["per_state_bal_acc"]
        with open(outf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(arm, rs, ts, round(res["final"]["bal_acc"], 4), round(res["seconds"], 1), flush=True)
os.remove(lock)
