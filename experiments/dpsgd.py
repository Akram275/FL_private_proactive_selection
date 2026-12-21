"""End-to-end DP (RQ4): federations trained with DP-SGD in every client.

The federations come from an existing results file (the selection is not repeated): the PFL federations of every
release, the first --n_random random federations and the federation of all clients. Every client runs DP-SGD
with Poisson sampling at rate B/n_i for R*K steps, and its noise multiplier is calibrated with a PLD accountant so
that its training alone is (eps2, delta)-DP for its own records. A selected client has also spent the release
budget eps1, and its total epsilon is the PLD composition of the release (a mu-GDP Gaussian mechanism) and of its
DP-SGD, which is stored per client.

    python experiments/dpsgd.py --dataset acs:ACSIncome --regime natural \\
        --source results/phase0_v2/ACSIncome_k5_eps1.0.jsonl --sel pfl --eps2 1,3,8
"""
import argparse, functools, json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel import dp
from fedsel.datasets import load_dataset
from fedsel.data import pooled, from_partition
from fedsel.partition import make_partition
from fedsel.fl.train import FLConfig, run_fl

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="acs:ACSIncome")
ap.add_argument("--regime", default="natural")
ap.add_argument("--N", type=int, default=50)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--source", required=True, help="results file holding the federations")
ap.add_argument("--sel", default="pfl", help="arm of the selected federations in the source file")
ap.add_argument("--eps1", type=float, default=1.0, help="release budget of the source selection")
ap.add_argument("--eps2", default="1,3,8")
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--n_random", type=int, default=10)
ap.add_argument("--train_seeds", type=int, default=2)
ap.add_argument("--no_all", action="store_true")
ap.add_argument("--class_weight", default="balanced")
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--partition_seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/dpsgd")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
tag = f"{a.dataset.replace(':', '-')}_{a.regime.replace(':', '-')}_k{a.k}_eps1{a.eps1}_eps2-{a.eps2.replace(',', '-')}"
outf = os.path.join(a.out, tag + ".jsonl")
lock = outf + ".lock"
try:
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
except FileExistsError:
    print(f"{tag}: locked by another runner, skipping", flush=True)
    raise SystemExit(0)
try:
    done = {json.loads(l)["run_id"] for l in open(outf)} if os.path.exists(outf) else set()
    ds = load_dataset(a.dataset)
    td0, defaults = ds["task"], ds["fl"]
    sch = td0.schema
    if a.regime == "natural":
        td = td0
    else:
        tr, te = pooled(td0)
        parts = make_partition(a.regime, tr.y, tr.codes, sch.variables, a.N, np.random.default_rng(a.partition_seed))
        td = from_partition(sch, tr, parts, te)
    clients = list(td.train)
    size = {c: len(td.train[c].y) for c in clients}

    feds = {}   # (arm, release seed) -> federation
    for l in open(a.source):
        r = json.loads(l)
        if r.get("fl", "fedavg") != "fedavg":
            continue
        if r["arm"] == a.sel or (r["arm"] == "random" and r["release_seed"] < a.n_random) \
                or (r["arm"] == "all" and not a.no_all):
            feds[(r["arm"] if r["arm"] != a.sel else "pfl", r["release_seed"])] = r["federation"]
    print(f"{tag}: {len(feds)} federations", flush=True)

    base = FLConfig(rounds=a.rounds, device=a.device, class_weight=a.class_weight, **defaults)
    steps = base.rounds * base.local_steps
    mu1 = dp.mu_for(a.eps1, a.delta)

    @functools.lru_cache(maxsize=None)
    def noise(n, eps2):
        return dp.dpsgd_noise_for(eps2, a.delta, min(1.0, base.batch / n), steps)

    @functools.lru_cache(maxsize=None)
    def total_eps(n, eps2):
        return dp.compose_with_dpsgd(mu1, noise(n, eps2), min(1.0, base.batch / n), steps, a.delta)

    eval_states = list(td.test)
    order = sorted(feds.items(), key=lambda kv: (kv[0][0] == "all", kv[0][0] == "random", kv[0][1]))
    for eps2 in [float(e) for e in a.eps2.split(",")]:
        for (arm, rs), fed in order:
            for ts in range(a.train_seeds):
                run_id = f"{arm}|{rs}|{ts}|eps2={eps2}|{'-'.join(fed) if len(fed) <= 10 else 'all'}"
                if run_id in done:
                    continue
                t0 = time.time()
                sig = [noise(size[c], eps2) for c in fed]
                cfg = FLConfig(**{**base.__dict__, "dp_noise": sig})
                res = run_fl(td, fed, cfg, seed=1000 * ts + rs, eval_states=eval_states)
                eps_tot = [total_eps(size[c], eps2) for c in fed] if arm == "pfl" else []
                rec = dict(run_id=run_id, dataset=a.dataset, regime=a.regime, k=a.k, eps1=a.eps1, eps2=eps2,
                           delta=a.delta, arm=arm, release_seed=rs, train_seed=ts, federation=fed,
                           class_weight=a.class_weight, noise_multiplier=sig, eps_total=eps_tot,
                           **{f"final_{key}": v for key, v in res["final"].items()},
                           history=res["history"], seconds=res["seconds"], calib_seconds=time.time() - t0 - res["seconds"])
                with open(outf, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(arm, rs, ts, eps2, len(fed), round(res["final"]["bal_acc"], 4),
                      round(float(np.median(eps_tot)), 3) if eps_tot else "-", round(res["seconds"], 1), flush=True)
finally:
    os.remove(lock)
