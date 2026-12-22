"""RQ7: clients that misreport their tables (natural ACS partition, k = 5, eps_1 = 1).

An adversary controls `a` clients (drawn at random among those that the honest selection leaves
out) and replaces their releases before the search. Every crafted table set goes through the same
Gaussian noise as an honest release, so the server cannot tell it apart by its noise.

Attacks
  edited      each adversary keeps its own tables but overwrites its (X, T) tables with the population
              tables scaled to its size, to look representative (a careless attack, whose marginals no
              longer agree across tables)
  fabricated  each adversary reports the tables of a dataset of its own size drawn from the population
              (public microdata), which are consistent and maximally representative
  exclusion   each adversary reports the tables of a dataset of its own size resampled from the records
              of a target client of the honest selection, to make the target redundant
  freeride    as fabricated, but the adversary then trains with labels drawn at random (low-quality data)

Defenses (applied to the pool before the search, both post-processing of the release)
  consistency  chi-square test of the agreement of every variable's marginals across the tables that
               contain it, under the known release noise (flag at p < 1e-3 / V)
  screening    robust z-score of the log total-variation distance between a client's (X, T) tables and
               the population's, two-sided (|z| > 3): it flags outliers and implausibly typical clients

    python experiments/strategic.py --task ACSIncome --out results/rev/strategic
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.stats import chi2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsel.data import load_task, ClientData, TaskData
from fedsel.tables import layout_for, make_release, client_counts
from fedsel.objective import Objective
from fedsel.search import local_search
from fedsel.fl.train import FLConfig, run_fl
from fedsel import dp

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="ACSIncome")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--eps", type=float, default=1.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--a", type=int, nargs="+", default=[1, 2, 5])
ap.add_argument("--a_train", type=int, default=2, help="number of adversaries of the trained configurations")
ap.add_argument("--release_seeds", type=int, default=5)
ap.add_argument("--train_seeds", type=int, default=2)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="results/rev/strategic")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
outf = os.path.join(a.out, f"{a.task}_k{a.k}_eps{a.eps}.jsonl")
done = {json.loads(l)["run_id"] for l in open(outf)} if os.path.exists(outf) else set()

td = load_task(a.task)
sch = td.schema
clients = list(td.train)
N = len(clients)
codes = {c: td.train[c].codes for c in clients}
sizes = np.array([len(td.train[c].y) for c in clients])
lay = layout_for(sch, "all")
sigma = dp.calibrate_sigma(a.eps, a.delta, lay.M)
pool_codes = np.concatenate([codes[c] for c in clients])
exact = np.stack([client_counts(codes[c], lay) for c in clients]).astype(np.float64)
pop = exact.sum(0)
xt = [lay.index(x, "label") for x in sch.non_sensitive]


def craft(kind, i, target, rng):
    n = sizes[i]
    if kind == "edited":
        v = exact[i].copy()
        for m in xt:
            o = lay.offsets[m]; d = lay.shapes[m][0] * lay.shapes[m][1]
            v[o:o + d] = pop[o:o + d] * n / pop[o:o + d].sum()
        return v
    if kind in ("fabricated", "freeride"):
        return client_counts(pool_codes[rng.integers(len(pool_codes), size=n)], lay).astype(np.float64)
    if kind == "exclusion":
        src = codes[clients[target]]
        return client_counts(src[rng.integers(len(src), size=n)], lay).astype(np.float64)
    raise ValueError(kind)


def consistency_flags(noisy):
    """chi-square agreement test of every variable's marginals across its tables."""
    V = len(lay.names)
    stat = np.zeros((len(noisy), V)); dof = np.zeros(V)
    for v in range(V):
        us, vs = [], []
        for m, (p, q) in enumerate(lay.pairs):
            if v not in (p, q):
                continue
            t = lay.table(noisy, m)                                   # [N, da, db]
            us.append(t.sum(-1) if v == p else t.sum(-2))
            vs.append(sigma ** 2 * (lay.shapes[m][1] if v == p else lay.shapes[m][0]))
        U = np.stack(us, 1); w = 1 / np.array(vs)                     # [N, J, d_v]
        ubar = (U * w[None, :, None]).sum(1) / w.sum()
        stat[:, v] = (((U - ubar[:, None]) ** 2) * w[None, :, None]).sum((1, 2))
        dof[v] = (U.shape[1] - 1) * U.shape[2]
    p = chi2.sf(stat, dof[None])
    return (p < 1e-3 / V).any(1)


def screening_flags(noisy):
    """two-sided robust z-score of the log TV distance of the (X, T) tables to the population."""
    d = np.zeros(len(noisy))
    for m in xt:
        P = np.clip(lay.table(noisy, m).reshape(len(noisy), -1), 0, None)
        P = P / P.sum(-1, keepdims=True)
        q = np.clip(lay.table(noisy.sum(0), m).reshape(-1), 0, None)
        d += 0.5 * np.abs(P - q / q.sum()).sum(-1) / len(xt)
    d = np.log(d + 1e-12)
    med = np.median(d); mad = 1.4826 * np.median(np.abs(d - med)) + 1e-12
    return np.abs((d - med) / mad) > 3


def select(noisy, pool):
    from fedsel.tables import Release
    rel = Release(lay, noisy[pool], sigma, [clients[i] for i in pool])
    obj = Objective(rel, sch, het_norm="entropy", rep_dir="reverse")
    w = local_search(obj, len(pool), a.k, seed=0, restarts=20).best
    return np.sort(np.asarray(pool)[w])


def train(fed_idx, adv, kind, rs):
    tdx = td
    if kind == "freeride" and set(fed_idx) & set(adv):
        tr = dict(td.train)
        r = np.random.default_rng(777 + rs)
        for i in set(fed_idx) & set(adv):
            cd = td.train[clients[i]]
            y = r.integers(sch.n_classes, size=len(cd.y))
            c2 = cd.codes.copy(); c2[:, sch.variables.index("label")] = y
            tr[clients[i]] = ClientData(cd.raw, y, c2, cd.x)
        tdx = TaskData(sch, tr, td.test)
    out = []
    for ts in range(a.train_seeds):
        cfg = FLConfig(device=a.device, class_weight="balanced")
        out.append(run_fl(tdx, [clients[i] for i in fed_idx], cfg, seed=1000 * ts + rs)["final"])
    return out


for rs in range(1, a.release_seeds + 1):
    honest = make_release(codes, lay, sigma, seed=rs, keep_exact=False).noisy
    h_sel = select(honest, list(range(N)))
    for kind in ("none", "edited", "fabricated", "exclusion", "freeride"):
        for na in (a.a if kind != "none" else [0]):
            rng = np.random.default_rng(100 * rs + na)
            outside = np.setdiff1d(np.arange(N), h_sel)
            adv = sorted(rng.choice(outside, na, replace=False).tolist()) if na else []
            target = int(rng.choice(h_sel))
            noisy = honest.copy()
            nrng = np.random.default_rng(10_000 + 100 * rs + na)
            for i in adv:
                noisy[i] = craft(kind, i, target, rng) + sigma * nrng.standard_normal(lay.D)
            flags = {"none": np.zeros(N, bool), "consistency": consistency_flags(noisy),
                     "screening": screening_flags(noisy)}
            for dname, fl in flags.items():
                run_id = f"{kind}|{na}|{dname}|{rs}"
                if run_id in done:
                    continue
                pool = [i for i in range(N) if not fl[i]]
                sel = select(noisy, pool)
                rec = dict(run_id=run_id, attack=kind, a=na, defense=dname, release_seed=rs,
                           adversaries=[clients[i] for i in adv], target=clients[target],
                           honest_selection=[clients[i] for i in h_sel], federation=[clients[i] for i in sel],
                           flagged=[clients[i] for i in np.flatnonzero(fl)],
                           adv_flagged=int(fl[adv].sum()) if adv else 0, honest_flagged=int(fl.sum() - (fl[adv].sum() if adv else 0)),
                           adv_included=len(set(sel) & set(adv)), target_excluded=int(target not in sel),
                           target_in_honest=1)
                if na == a.a_train or kind == "none":
                    res = train(sel, adv, kind, rs)
                    for key in ("bal_acc", "worst_bal_acc_SEX", "worst_bal_acc_RAC1P", "acc", "auc"):
                        rec[f"final_{key}"] = float(np.mean([r[key] for r in res]))
                with open(outf, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(run_id, "adv in fed", rec["adv_included"], "flagged adv", rec["adv_flagged"],
                      "honest flagged", rec["honest_flagged"], rec.get("final_bal_acc"), flush=True)
