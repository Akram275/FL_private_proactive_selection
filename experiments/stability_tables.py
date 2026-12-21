"""Empirical validation of the stability analysis (paper Sec. 7) with the frozen objective.

  spearman: Spearman correlation between the noisy and the exact objective over 2,000 random
            federations (k=5), 3 releases, for every task x domains x pair set x eps.
  std:      linearized std of PFL(W) and of PFL(W') - PFL(W) (Props. linear and swap, computed
            by automatic differentiation) against Monte Carlo over 300 releases, ACSIncome,
            coarse domains, all pairs, eps = 1, four random federations and random neighbours.
Writes results/stability_spearman.csv and results/stability_std.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel import dp  # noqa: E402
from fedsel.data import load_task  # noqa: E402
from fedsel.objective import Objective  # noqa: E402
from fedsel.tables import layout_for, make_release  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["spearman", "std", "both"], default="both")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--mc", type=int, default=300)
ap.add_argument("--out", default="results")
a = ap.parse_args()
torch.set_num_threads(a.threads)
TASKS = ["ACSIncome", "ACSEmployment", "ACSPublicCoverage", "ACSTravelTime"]

if a.part in ("spearman", "both"):
    rows = []
    for task in TASKS:
        for domain in ["coarse", "fine"]:
            td = load_task(task, domain=domain)
            sch = td.schema
            S = list(td.train)
            codes = {s: td.train[s].codes for s in S}
            rng = np.random.default_rng(0)
            R = np.stack([np.sort(rng.choice(len(S), 5, replace=False)) for _ in range(2000)])
            for pairs in ["all", "targeted"]:
                lay = layout_for(sch, pairs)
                ex = Objective(make_release(codes, lay, 1.0, seed=0), sch, use_exact=True)(R)
                for eps in [1.0, 4.0]:
                    sig = dp.calibrate_sigma(eps, 1e-5, lay.M)
                    rho = [spearmanr(ex, Objective(make_release(codes, lay, sig, seed=s, keep_exact=False),
                                                   sch)(R)).correlation for s in (1, 2, 3)]
                    rows.append(dict(task=task, domain=domain, pairs=pairs, eps=eps, M=lay.M,
                                     sigma=sig, spearman=float(np.mean(rho)), spearman_sd=float(np.std(rho))))
                    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "stability_spearman.csv"), index=False)

if a.part in ("std", "both"):
    td = load_task("ACSIncome", domain="coarse")
    sch = td.schema
    S = list(td.train)
    codes = {s: td.train[s].codes for s in S}
    lay = layout_for(sch, "all")
    sig = dp.calibrate_sigma(1.0, 1e-5, lay.M)
    base = make_release(codes, lay, sig, seed=0)
    ex = Objective(base, sch, use_exact=True)
    rng = np.random.default_rng(7)
    pairs = []
    for _ in range(4):
        W = sorted(rng.choice(len(S), 5, replace=False).tolist())
        out = rng.choice(W)
        inn = rng.choice([i for i in range(len(S)) if i not in W])
        pairs.append((W, sorted([i for i in W if i != out] + [int(inn)])))
    feds = [p for pr in pairs for p in pr]
    vals = []
    for s in range(1, a.mc + 1):
        vals.append(Objective(make_release(codes, lay, sig, seed=s, keep_exact=False), sch)(np.array(feds)))
    vals = np.array(vals)                                    # [mc, 8]
    true = ex(np.array(feds))
    rows = []
    for j, (W, W2) in enumerate(pairs):
        d_mc = vals[:, 2 * j + 1] - vals[:, 2 * j]
        rows.append(dict(W=" ".join(S[i] for i in W), W2=" ".join(S[i] for i in W2),
                         std_mc=float(vals[:, 2 * j].std()), std_pred=ex.noise_std(W),
                         bias_mc=float(vals[:, 2 * j].mean() - true[2 * j]),
                         dstd_mc=float(d_mc.std()), dstd_pred=ex.swap_std(W, W2),
                         dstd_naive=float(np.sqrt(2 / 5) * ex.noise_std(W)),
                         d_true=float(true[2 * j + 1] - true[2 * j]),
                         wrong_mc=float(np.mean(np.sign(d_mc) != np.sign(true[2 * j + 1] - true[2 * j])))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "stability_std.csv"), index=False)
