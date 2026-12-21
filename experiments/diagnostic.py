"""Pre-training diagnostic: the heterogeneity of the whole client pool, estimated by the server from the release.

For every partition of the evaluation, the release at eps1=1 gives the normalized heterogeneity of all N clients,
U(X,T|C) = I(C;X,T)/H(X,T), and the label heterogeneity I(C;T), both from the noisy tables (seeds 1-3) and from the
exact ones. The script joins them with the gain of the selection over random federations (balanced accuracy, points)
read from the results files, and writes results/diagnostic.json.

    python experiments/diagnostic.py
"""
import argparse, collections, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel import dp
from fedsel.datasets import load_dataset
from fedsel.data import pooled, from_partition
from fedsel.partition import make_partition
from fedsel.tables import layout_for, make_release
from fedsel.objective import Objective

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/diagnostic.json")
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()

REG = ["label:0.1", "label:0.5", "label:1", "label:5", "iid", "quantity:1", "outliers:5:label"]
PLAN = [("acs:ACSIncome", REG + ["feature:SEX:0.5", "outliers:5:group:RAC1P:2", "classes:1", "natural"]),
        ("acs:ACSEmployment", ["natural"]), ("acs:ACSPublicCoverage", ["natural"]), ("acs:ACSTravelTime", ["natural"]),
        ("celeba", REG + ["feature:Male:0.5", "outliers:5:group:Young:0", "classes:1"]),
        ("cifar10", REG + ["classes:2", "classes:1"])]


def result_file(ds, reg):
    if reg == "natural":
        return f"results/phase0_cb/{ds.split(':')[1]}_k5_eps1.0.jsonl", "pfl"
    pre = ds.replace(":", "-")
    d = "results/heterogeneity_cb" if ds.startswith("acs") else "results/heterogeneity_v2"
    return f"{d}/{pre}_{reg.replace(':', '-')}_N50_k5_eps1.0.jsonl", "pfl_cov"


def gain(ds, reg):
    f, sel = result_file(ds, reg)
    if not os.path.exists(f):
        return None
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(f):
        r = json.loads(l)
        if r.get("fl", "fedavg") == "fedavg":
            g[r["arm"]][tuple(r["federation"])].append(r["final_bal_acc"])
    m = lambda arm: np.mean([np.mean(v) for v in g[arm].values()])
    if sel not in g or "random" not in g:
        return None
    rnd = np.array([np.mean(v) for v in g["random"].values()])
    pct = np.mean([(rnd < np.mean(v)).mean() for v in g[sel].values()]) * 100
    return {"gain": 100 * (m(sel) - m("random")), "pct": pct, "random_p10_gap": 100 * (m(sel) - np.percentile(rnd, 10))}


res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for ds_name, regs in PLAN:
    todo = [r for r in regs if f"{ds_name}|{r}" not in res]
    if not todo:
        continue
    ds = load_dataset(ds_name)
    td0 = ds["task"]
    sch = td0.schema
    lay = layout_for(sch, "all")
    sigma = dp.calibrate_sigma(1.0, 1e-5, lay.M)
    for reg in todo:
        if reg == "natural":
            td = td0
        else:
            tr, te = pooled(td0)
            parts = make_partition(reg, tr.y, tr.codes, sch.variables, 50, np.random.default_rng(0))
            td = from_partition(sch, tr, parts, te)
        codes = {c: td.train[c].codes for c in td.train}
        N = len(codes)
        allc = np.arange(N)[None]
        ex = Objective(make_release(codes, lay, 1.0, seed=0), sch, use_exact=True)
        t_ex = {k: float(v[0]) for k, v in ex.terms(allc).items()}
        noisy = []
        for s in range(1, a.seeds + 1):
            ob = Objective(make_release(codes, lay, sigma, seed=s, keep_exact=False), sch)
            noisy.append({k: float(v[0]) for k, v in ob.terms(allc).items()})
        rec = {"dataset": ds_name, "regime": reg, "het_exact": t_ex["het"],
               "het_noisy": float(np.mean([n["het"] for n in noisy])),
               "het_noisy_sd": float(np.std([n["het"] for n in noisy])), **(gain(ds_name, reg) or {})}
        res[f"{ds_name}|{reg}"] = rec
        json.dump(res, open(a.out, "w"), indent=1)
        print(rec, flush=True)
