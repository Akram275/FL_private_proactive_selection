"""Summarize RQ5 heterogeneity runs: one row per (dataset, regime), FedAvg only.

Columns: mean over federations (each averaged over train seeds) of accuracy, balanced accuracy and
worst-group balanced accuracy for the selected (noisy, exact) arms and the random federations, the percentile of the
noisy selections among random federations, and the label heterogeneity I(C;Y) of each arm.
"""
import argparse, collections, glob, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/heterogeneity_v2")
ap.add_argument("--metric", default="acc")
ap.add_argument("--sel", default="pfl_cov", help="arm reported as the selection (pfl_cov = final objective)")
a = ap.parse_args()

ARMS = [a.sel, a.sel + "_exact", "random", "size_match", "all"]
print(f"{'file':42s} " + " ".join(f"{x[:10]:>10s}" for x in ARMS) + "   pct(hn)  I(C;Y) hn/rand   bal hn/rand   eodSEX hn/rand   wbalSEX hn/rand   pos hn/rand")
for f in sorted(glob.glob(os.path.join(a.dir, "*.jsonl"))):
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(f):
        r = json.loads(l)
        if r.get("fl", "fedavg") == "fedavg":
            g[r["arm"]][tuple(r["federation"])].append(r)
    def per_fed(arm, k):
        return np.array([np.mean([r.get("final_" + k, np.nan) for r in rs]) for rs in g[arm].values()]) if arm in g else np.array([np.nan])
    def icy(arm):
        return np.nanmean([rs[0].get("I_C_Y", np.nan) for rs in g[arm].values()]) if arm in g else np.nan
    cells = [f"{np.nanmean(per_fed(x, a.metric)):10.4f}" if x in g else f"{'-':>10s}" for x in ARMS]
    rnd = per_fed("random", a.metric)
    pct = np.mean([(rnd < v).mean() for v in per_fed(a.sel, a.metric)]) * 100 if a.sel in g else np.nan
    nr = len(g["random"]) if "random" in g else 0
    name = os.path.basename(f).replace("_N50_k5_eps1.0.jsonl", "") + f" (r={nr})"
    def pair(k): return f"{np.nanmean(per_fed(a.sel, k)):.3f}/{np.nanmean(per_fed('random', k)):.3f}"
    print(f"{name:42s} " + " ".join(cells) + f"   {pct:6.0f}   {icy(a.sel):.3f}/{icy('random'):.3f}   "
          f"{pair('bal_acc')}   {pair('eod_SEX')}   {pair('worst_bal_acc_SEX')}   {pair('pos_rate')}")
