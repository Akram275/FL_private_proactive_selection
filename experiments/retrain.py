"""Retrain the federations already selected in a results file with another training configuration.

Selection does not depend on how the federation is trained afterwards, so changing the training recipe needs no
new selection: this script reads every FedAvg record of --source, keeps the arms named in --arms, and trains each
(arm, release seed, train seed, federation) again with the same seed and the extra FLConfig options. The output
file has the same name in --out, so the table scripts read it with --dir. Runs already in the output are skipped,
so the script can be called again as the source file grows.

    python experiments/retrain.py --dataset acs:ACSIncome --regime label:0.1 \\
        --source results/heterogeneity_v2 --out results/heterogeneity_cb --class_weight balanced
    python experiments/retrain.py --dataset acs:ACSIncome --regime natural --fl all --shard 0/4 \\
        --src_file results/phase0_v2/ACSIncome_k5_eps1.0.jsonl --out_file results/phase0_cb/ACSIncome_k5_eps1.0.jsonl

With --fl all, the reactive variants of phase0.py are retrained too (FedProx and SCAFFOLD as algorithms, the
participation strategies at max(2, k//2) clients per round, as in phase0.py). --shard i/n splits the runs of one
file between n workers, each under its own lock.
"""
import argparse, json, os, sys, zlib
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.datasets import load_dataset
from fedsel.data import pooled, from_partition
from fedsel.partition import make_partition, heterogeneity_stats
from fedsel.fl.train import FLConfig, run_fl

KEEP = ("pfl_cov,pfl_cov_exact,random,size_match,all,grad_dp,divfl_dp,fedbary,gtg,"
        "pfl_cov_norel,pfl_cov_nored,pfl_cov_nodir,pfl_cov_noprx,pfl_cov_nohet,pfl_cov_norep")
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="acs:ACSIncome")
ap.add_argument("--regime", required=True)
ap.add_argument("--N", type=int, default=50)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--source", default="results/heterogeneity_v2")
ap.add_argument("--out", default="results/heterogeneity_cb")
ap.add_argument("--arms", default=KEEP)
ap.add_argument("--class_weight", default="balanced")
ap.add_argument("--src_file", default=None, help="source file (overrides --source and the file name)")
ap.add_argument("--out_file", default=None, help="output file (overrides --out and the file name)")
ap.add_argument("--fl", default="fedavg", help="fedavg | all (also the reactive variants of phase0.py)")
ap.add_argument("--shard", default="0/1", help="i/n: this worker runs the run ids whose hash is i mod n")
ap.add_argument("--random_train_seeds", type=int, default=None,
                help="keep only the random federations' runs with train_seed below this (default: all)")
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--partition_seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
tag = f"{a.dataset.replace(':', '-')}_{a.regime.replace(':', '-')}_N{a.N}_k{a.k}_eps{a.eps}"
src = a.src_file or os.path.join(a.source, tag + ".jsonl")
outf = a.out_file or os.path.join(a.out, tag + ".jsonl")
os.makedirs(os.path.dirname(outf), exist_ok=True)
si, sn = (int(x) for x in a.shard.split("/"))
lock = outf + (".retrain.lock" if sn == 1 else f".retrain{si}of{sn}.lock")
try:
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
except FileExistsError:
    print(f"{tag}: locked by another runner, skipping", flush=True)
    raise SystemExit(0)
try:
    done = {json.loads(l)["run_id"] for l in open(outf)} if os.path.exists(outf) else set()
    keep = set(a.arms.split(","))
    todo = {}
    for l in open(src):
        r = json.loads(l)
        if (a.fl == "all" or r.get("fl", "fedavg") == "fedavg") and r["arm"] in keep and r["run_id"] not in done \
                and zlib.crc32(r["run_id"].encode()) % sn == si \
                and not (r["arm"] == "random" and a.random_train_seeds is not None
                         and r["train_seed"] >= a.random_train_seeds):
            todo[r["run_id"]] = r
    print(f"{tag}: {len(todo)} trainings to run", flush=True)
    if todo:
        ds = load_dataset(a.dataset)
        td0, defaults = ds["task"], ds["fl"]
        sch = td0.schema
        if a.regime == "natural":
            td = td0
        else:
            tr, te = pooled(td0)
            parts = make_partition(a.regime, tr.y, tr.codes, sch.variables, a.N,
                                   np.random.default_rng(a.partition_seed))
            td = from_partition(sch, tr, parts, te)
        eval_states = list(td.test)
        # order: the arms the tables need most first, random federations last
        order = sorted(todo.values(), key=lambda r: (r.get("fl", "fedavg") != "fedavg", r["arm"] == "random",
                                                       r["arm"] == "all", r["run_id"]))
        for r in order:
            v = r.get("fl", "fedavg")
            extra = {} if v == "fedavg" else {"algorithm": v} if v in ("fedprox", "scaffold", "fedadam") \
                else {"selector": v, "per_round": max(2, a.k // 2)}
            cfg = FLConfig(rounds=a.rounds, device=a.device, class_weight=a.class_weight, **defaults, **extra)
            res = run_fl(td, r["federation"], cfg, seed=1000 * r["train_seed"] + r["release_seed"],
                         eval_states=eval_states)
            rec = {k: v for k, v in r.items()
                   if not k.startswith("final_") and k not in ("history", "seconds", "per_state_acc",
                                                                "per_state_bal_acc")}
            if "per_state_acc" in r:                    # recomputed, never copied from the source run
                rec["per_state_acc"] = res["per_state_acc"]
                rec["per_state_bal_acc"] = res["per_state_bal_acc"]
            rec.update(class_weight=a.class_weight, **{f"final_{key}": v for key, v in res["final"].items()},
                       history=res["history"], seconds=res["seconds"])
            with open(outf, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(r["arm"], v, r["release_seed"], r["train_seed"], len(r["federation"]),
                  round(res["final"]["bal_acc"], 4), round(res["seconds"], 1), flush=True)
finally:
    os.remove(lock)
