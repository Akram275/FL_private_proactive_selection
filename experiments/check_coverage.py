"""Selection-only check of the representativeness direction (EVAL_PLAN.md, pre-registered criteria).

For each (dataset, regime) it selects federations with the current objective (forward KL) and with
the coverage objective (reverse KL), on the exact tables and on the same three noisy releases as
experiments/heterogeneity.py, and reports how many outlier clients they contain, the total-variation
distance of their label distribution to the population and the number of classes they cover.
On natural ACSIncome it also reports criterion 3: the Spearman correlation between the noisy and
the exact objective over 2,000 random federations at eps1 = 1.
"""
import argparse

import numpy as np
import torch
from scipy.stats import spearmanr

from fedsel import dp
from fedsel.data import from_partition, pooled
from fedsel.datasets import load_dataset
from fedsel.objective import Objective
from fedsel.partition import make_partition
from fedsel.search import local_search
from fedsel.tables import layout_for, make_release

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()
torch.set_num_threads(a.threads)

PLAN = {"acs:ACSIncome": ["outliers:5:label", "classes:1", "label:0.1", "label:1", "natural"],
        "cifar10": ["outliers:5:label", "label:0.1", "label:0.5", "classes:2"],
        "celeba": ["outliers:5:label", "classes:1", "label:0.1", "label:1"]}

for name, regimes in PLAN.items():
    td0 = load_dataset(name)["task"]
    sch = td0.schema
    for reg in regimes:
        if reg == "natural":
            td, m_out = td0, 0
        else:
            tr, te = pooled(td0)
            parts = make_partition(reg, tr.y, tr.codes, sch.variables, 50, np.random.default_rng(0))
            td = from_partition(sch, tr, parts, te)
            m_out = int(reg.split(":")[1]) if reg.startswith("outliers") else 0
        cl = list(td.train)
        N = len(cl)
        nc = int(max(int(td.train[c].y.max()) for c in cl)) + 1
        H = np.stack([np.bincount(td.train[c].y, minlength=nc) for c in cl])
        pop = H.sum(0) / H.sum()
        out_ids = set(range(N - m_out, N))
        codes = {c: td.train[c].codes for c in cl}
        lay = layout_for(sch, "all")
        sigma = dp.calibrate_sigma(1.0, 1e-5, lay.M)
        ref = make_release(codes, lay, 1.0, seed=0)
        rels = [make_release(codes, lay, sigma, seed=rs, keep_exact=False) for rs in (1, 2, 3)]

        def desc(w):
            h = H[list(w)].sum(0)
            p = h / h.sum()
            return (len(out_ids & set(int(i) for i in w)), 0.5 * np.abs(p - pop).sum(), int((p > 0.01).sum()))

        print(f"== {name} {reg}  (classes {nc}, outlier clients {m_out})", flush=True)
        for rd in ("forward", "reverse"):
            ex = Objective(ref, sch, use_exact=True, rep_dir=rd)
            rows = [desc(local_search(ex, N, 5, seed=0, restarts=20).best)]
            for rs, rel in zip((1, 2, 3), rels):
                rows.append(desc(local_search(Objective(rel, sch, rep_dir=rd), N, 5, seed=rs, restarts=20).best))
            txt = " | ".join(f"{'exact' if i == 0 else f'noisy{i}'}: out={o} tv={t:.3f} cls={c}"
                             for i, (o, t, c) in enumerate(rows))
            print(f"  {rd:8s} {txt}", flush=True)
        if reg == "natural":
            rng = np.random.default_rng(0)
            R = np.stack([np.sort(rng.choice(N, 5, replace=False)) for _ in range(2000)])
            for rd in ("forward", "reverse"):
                e = Objective(ref, sch, use_exact=True, rep_dir=rd)(R)
                rhos = [spearmanr(e, Objective(rel, sch, rep_dir=rd)(R)).correlation for rel in rels]
                print(f"  criterion 3 [{rd}] Spearman noisy vs exact: " + " ".join(f"{r:.3f}" for r in rhos), flush=True)
