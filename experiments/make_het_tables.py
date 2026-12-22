"""LaTeX tables of RQ5 (controlled heterogeneity) and of the term ablation, from results/heterogeneity_v2
(CelebA, CIFAR-10) and results/heterogeneity_cb (ACSIncome, retrained with a class-balanced loss).

Every number in the tables comes from this script. A federation's score is the mean over its training
seeds, an arm's score is the mean over its federations. A selected cell carries as subscript the percentile of
its federations among the 20 random federations. The selection is often the same federation for all release
seeds, so a rank test between arms has no power, and the percentile is the honest summary.

    python experiments/make_het_tables.py            # writes ../paper/tables/het_*.tex
"""
import argparse, collections, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/heterogeneity_v2")
ap.add_argument("--acs_dir", default="results/heterogeneity_cb",
                help="ACSIncome results (class-balanced training, since its label is imbalanced)")
ap.add_argument("--out", default="../paper/tables")
ap.add_argument("--sel", default="pfl_cov")
ap.add_argument("--rev", default="results/rev")
ap.add_argument("--partition_seeds", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

DS = {"acs": ("acs-ACSIncome", "ACSIncome", "SEX", "RAC1P"),
      "celeba": ("celeba", "CelebA", "Male", "Young"),
      "cifar": ("cifar10", "CIFAR-10", None, None)}
# (row label, regime tag per dataset); None = regime not run on that dataset
# regimes where clients differ in what they hold (headline), the others go to the appendix (guidelines 2 and 6)
APP_LABELS = {"1 class per client", r"feature skew (sex) $\alpha=0.5$", r"quantity skew $\sigma_{\log}=1$", "IID",
              "IID + 5 minority-group clients"}
REGIMES = [
    (r"label skew $\alpha=0.1$", {"acs": "label-0.1", "celeba": "label-0.1", "cifar": "label-0.1"}),
    (r"label skew $\alpha=0.5$", {"acs": "label-0.5", "celeba": "label-0.5", "cifar": "label-0.5"}),
    (r"label skew $\alpha=1$", {"acs": "label-1", "celeba": "label-1", "cifar": "label-1"}),
    (r"label skew $\alpha=5$", {"acs": "label-5", "celeba": "label-5", "cifar": "label-5"}),
    (r"2 classes per client", {"cifar": "classes-2"}),
    (r"1 class per client", {"acs": "classes-1", "celeba": "classes-1", "cifar": "classes-1"}),
    (r"feature skew (sex) $\alpha=0.5$", {"acs": "feature-SEX-0.5", "celeba": "feature-Male-0.5"}),
    (r"quantity skew $\sigma_{\log}=1$", {"acs": "quantity-1", "celeba": "quantity-1", "cifar": "quantity-1"}),
    (r"IID", {"acs": "iid", "celeba": "iid", "cifar": "iid"}),
    (r"IID + 5 minority-label clients", {"acs": "outliers-5-label", "celeba": "outliers-5-label",
                                          "cifar": "outliers-5-label"}),
    (r"IID + 5 minority-group clients", {"acs": "outliers-5-group-RAC1P-2", "celeba": "outliers-5-group-Young-0"}),
]


def _read(f, g, rename=None):
    if not os.path.exists(f):
        return False
    for l in open(f):
        r = json.loads(l)
        if r.get("fl", "fedavg") == "fedavg":     # fairness-aware retrainings are reported separately
            arm = rename.get(r["arm"], r["arm"]) if rename else r["arm"]
            g[arm][tuple(r["federation"])].append(r)
    return True


def load(ds, reg, only0=False):
    """One dict arm -> federation -> records per partition seed. Partition seed 0 comes from the first runs
    (results/heterogeneity_*) and the label-count arm of results/rev/het, seeds 1 and 2 from results/rev.
    only0: partition seed 0 only (the term ablations were run on it alone)."""
    gs = []
    for ps in range(1 if only0 else a.partition_seeds):
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        new = os.path.join(a.rev, "het", f"{DS[ds][0]}_{reg}_ps{ps}_N50_k5_eps1.0.jsonl")
        if ps == 0:
            ok = _read(os.path.join(a.acs_dir if ds == "acs" else a.dir, f"{DS[ds][0]}_{reg}_N50_k5_eps1.0.jsonl"), g)
            _read(new, g, {"pfl": a.sel})
        else:
            ok = _read(new, g, {"pfl": a.sel})
            _read(os.path.join(a.rev, f"bl_ps{ps}", f"{DS[ds][0]}_{reg}_N50_k5_eps1.0.jsonl"), g)
        if ok and "random" in g:
            gs.append(g)
    return gs or None


def per_fed(g, arm, key):
    if g is None or arm not in g:
        return np.array([])
    return np.array([np.nanmean([r.get("final_" + key, np.nan) for r in rs]) for rs in g[arm].values()])


def cell(gs, arm, key, ref="random", mark=True):
    """Mean over partition seeds of the mean over federations. For a selected arm, the subscript is the
    percentile of its federations among the random federations of the same partition, averaged."""
    if not gs:
        return "--"
    ms, ps = [], []
    for g in gs:
        x = per_fed(g, arm, key)
        if x.size == 0 or np.all(np.isnan(x)):
            continue
        ms.append(np.nanmean(x))
        r = per_fed(g, ref, key)
        r = r[~np.isnan(r)]
        if r.size:
            ps.append(np.nanmean([(r < v).mean() + 0.5 * (r == v).mean() for v in x]) * 100)
    if not ms:
        return "--"
    s = f"{np.mean(ms):.3f}"
    if mark and arm != ref and ps:
        s += rf"$_{{{np.mean(ps):.0f}}}$"
    return s


def write(name, lines):
    with open(os.path.join(a.out, name), "w") as f:
        f.write("% generated by code/experiments/make_het_tables.py, do not edit\n" + "\n".join(lines) + "\n")
    print("wrote", name)


# 1) balanced accuracy, PFL / random / all clients, three datasets
def bacc_table(fn, main):
  L = [r"\begin{tabular}{l" + "ccc" * 3 + "}", r"\toprule",
     " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DS[d][1]}}}" for d in DS) + r"\\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
     "Regime" + " & PFL & random & all" * 3 + r"\\", r"\midrule"]
  for lab, tags in REGIMES:
    if (lab in APP_LABELS) == main:
        continue
    row = [lab]
    for d in DS:
        g = load(d, tags[d]) if d in tags else None
        row += [cell(g, a.sel, "bal_acc"), cell(g, "random", "bal_acc"), cell(g, "all", "bal_acc", mark=False)] \
            if g else ["", "", ""]
    L.append(" & ".join(row) + r"\\")
  L += [r"\bottomrule", r"\end{tabular}"]
  write(fn, L)


bacc_table("het_bacc.tex", True)
bacc_table("het_bacc_app.tex", False)

# 2) fairness: worst-group balanced accuracy (ACSIncome sex/race, CelebA sex/age), PFL / random
def wg_table(fn, main):
  L = [r"\begin{tabular}{l" + "cc" * 4 + "}", r"\toprule",
     r" & \multicolumn{4}{c}{ACSIncome} & \multicolumn{4}{c}{CelebA}\\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
     r" & \multicolumn{2}{c}{$\wg$ sex} & \multicolumn{2}{c}{$\wg$ race} & \multicolumn{2}{c}{$\wg$ sex}"
     r" & \multicolumn{2}{c}{$\wg$ age}\\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
     "Regime" + " & PFL & random" * 4 + r"\\", r"\midrule"]
  for lab, tags in REGIMES:
    if "acs" not in tags and "celeba" not in tags or (lab in APP_LABELS) == main:
        continue
    row = [lab]
    for d in ("acs", "celeba"):
        g = load(d, tags[d]) if d in tags else None
        for s in DS[d][2:]:
            k = "worst_bal_acc_" + s
            row += [cell(g, a.sel, k), cell(g, "random", k)] if g else ["", ""]
    L.append(" & ".join(row) + r"\\")
  L += [r"\bottomrule", r"\end{tabular}"]
  write(fn, L)


wg_table("het_wg.tex", True)
wg_table("het_wg_app.tex", False)

# 3) term ablation on ACSIncome: balanced accuracy / WG sex for PFL without each term
ABL_REG = [("label-0.1", r"$\alpha=0.1$"), ("label-0.5", r"$\alpha=0.5$"), ("label-1", r"$\alpha=1$"),
           ("label-5", r"$\alpha=5$"), ("feature-SEX-0.5", "feature"), ("quantity-1", "quantity"),
           ("iid", "IID"), ("outliers-5-label", "+label out."), ("outliers-5-group-RAC1P-2", "+group out.")]
ARMS = [(a.sel, "PFL"), (a.sel + "_norel", "without relevance"), (a.sel + "_nored", "without redundancy"),
        (a.sel + "_nodir", "without direct bias"), (a.sel + "_noprx", "without proxy bias"),
        (a.sel + "_nohet", "without heterogeneity"), (a.sel + "_norep", "without representativeness"),
        ("random", "random")]
G = {r: load("acs", r, only0=True) for r, _ in ABL_REG}
for key, fn in (("bal_acc", "het_ablation_bacc.tex"), ("worst_bal_acc_SEX", "het_ablation_wg.tex")):
    L = [r"\begin{tabular}{l" + "c" * len(ABL_REG) + "}", r"\toprule",
         r" & \multicolumn{4}{c}{label skew} & & & & \multicolumn{2}{c}{IID +}\\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){9-10}",
         "Objective & " + " & ".join(x for _, x in ABL_REG) + r"\\", r"\midrule"]
    for arm, lab in ARMS:
        if arm == "random":
            L.append(r"\midrule")
        L.append(lab + " & " + " & ".join(cell(G[r], arm, key) for r, _ in ABL_REG) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fn, L)

# 4) het / rep ablation on the image datasets (balanced accuracy)
IMG = [("celeba", "label-0.1"), ("celeba", "label-0.5"), ("celeba", "label-1"), ("celeba", "feature-Male-0.5"),
       ("celeba", "outliers-5-label"), ("cifar", "label-0.1"), ("cifar", "label-0.5"), ("cifar", "classes-2"),
       ("cifar", "outliers-5-label")]
L = [r"\begin{tabular}{l" + "c" * len(IMG) + "}", r"\toprule",
     r" & \multicolumn{5}{c}{CelebA} & \multicolumn{4}{c}{CIFAR-10}\\",
     r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}",
     r"Objective & $\alpha=0.1$ & $\alpha=0.5$ & $\alpha=1$ & feature & +label out. & $\alpha=0.1$ & $\alpha=0.5$"
     r" & 2 classes & +label out.\\", r"\midrule"]
GI = {(d, r): load(d, r, only0=True) for d, r in IMG}
for arm, lab in [ARMS[0], ARMS[5], ARMS[6], ARMS[7]]:
    if arm == "random":
        L.append(r"\midrule")
    L.append(lab + " & " + " & ".join(cell(GI[x], arm, "bal_acc") for x in IMG) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("het_ablation_img.tex", L)

# 5) selection baselines in the controlled regimes: balanced accuracy, one block per dataset
BL_MAIN = [("$\\alpha=0.1$", "label-0.1"), ("$0.5$", "label-0.5"), ("$1$", "label-1"), ("$5$", "label-5"),
           ("label out.", "outliers-5-label")]
BL_APP = [("feature", "feature"), ("quantity", "quantity-1"), ("IID", "iid"), ("group out.", "outliers-5-group")]
BL_ARMS = [(a.sel, "PFL ($\\eps_1=1$)"), ("labelcount", "Label counts (DP)"), ("grad_dp", "Gradient alignment (DP)"), ("divfl_dp", "DivFL (DP)"),
           ("fedbary", "FedBary (no DP)"), ("gtg", "GTG-Shapley (oracle)"), ("random", "random")]


def regime_tag(d, short):
    for _, tags in REGIMES:
        t = tags.get(d)
        if t and (t == short or (short in ("feature", "outliers-5-group") and t.startswith(short))):
            return t
    return None


def baseline_table(key, fn, datasets, BL_REG):
    if BL_REG is BL_MAIN:
        head = [r"& & \multicolumn{4}{c}{label skew} & IID +\\", r"\cmidrule(lr){3-6}\cmidrule(lr){7-7}"]
    else:
        head = [r"& & & & & IID +\\", r"\cmidrule(lr){6-6}"]
    L = [r"\begin{tabular}{ll" + "c" * len(BL_REG) + "}", r"\toprule"] + head + [
         r"Data & Selection & " + " & ".join(x for x, _ in BL_REG) + r"\\"]
    for d in datasets:
        L.append(r"\midrule")
        G5 = {s: (load(d, regime_tag(d, s)) if regime_tag(d, s) else None) for _, s in BL_REG}
        for i, (arm, lab) in enumerate(BL_ARMS):
            first = rf"\multirow{{{len(BL_ARMS)}}}{{*}}{{{DS[d][1]}}}" if i == 0 else ""
            L.append(first + " & " + lab + " & " + " & ".join(cell(G5[s], arm, key) if G5[s] else ""
                                                           for _, s in BL_REG) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fn, L)


baseline_table("bal_acc", "het_baselines.tex", list(DS), BL_MAIN)
baseline_table("bal_acc", "het_baselines_app.tex", list(DS), BL_APP)
# threshold-free check: AUC (binary tasks only, CIFAR-10 has ten balanced classes)
baseline_table("auc", "het_baselines_auc.tex", ["acs", "celeba"], BL_MAIN)
baseline_table("auc", "het_baselines_auc_app.tex", ["acs", "celeba"], BL_APP)
