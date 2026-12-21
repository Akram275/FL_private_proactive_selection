"""RQ3 figure: per-state effect of the selection on the natural state partition (class-balanced training).

For every state, the balanced accuracy of the model trained on the selected federation (mean over the federations
of the five releases and their training seeds) minus the mean over the random federations, in points. States are
sorted by this difference. Orange states belong to at least one selected federation, blue states to none, so the
blue dots measure how the selection serves the clients it leaves out. The gray band is the 10th to 90th percentile
of the random federations on that state, around their mean.

    python experiments/make_perstate_fig.py     # writes ../paper/figures/perstate.pdf and prints the summary
"""
import argparse, collections, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/phase0_cb_perstate2")
ap.add_argument("--out", default="../paper/figures/perstate.pdf")
a = ap.parse_args()

TASKS = [("ACSIncome", "Income"), ("ACSEmployment", "Employment"),
         ("ACSPublicCoverage", "PublicCoverage"), ("ACSTravelTime", "TravelTime")]
OUT_C, IN_C = "#257de0", "#f47230"           # categorical slots 1 and 2 of the reference palette
INK, INK2, GRID, BAND = "#191919", "#666666", "#e5e5e5", "#e8e8e8"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "serif"})
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.2), sharey=False)
summary = {}
for ax, (task, title) in zip(axes.flat, TASKS):
    R = collections.defaultdict(list)
    for l in open(os.path.join(a.dir, f"{task}_k5_eps1.0.jsonl")):
        r = json.loads(l)
        R[r["arm"]].append(r)
    states = list(R["random"][0]["per_state_bal_acc"])
    rnd = {s: 100 * np.array([r["per_state_bal_acc"][s] for r in R["random"]]) for s in states}
    pfl = {s: 100 * np.mean([r["per_state_bal_acc"][s] for r in R["pfl"]]) for s in states}
    sel = {s for r in R["pfl"] for s in r["federation"]}
    d = {s: pfl[s] - rnd[s].mean() for s in states}
    order = sorted(states, key=lambda s: d[s])
    x = np.arange(len(order))
    lo = [np.percentile(rnd[s], 10) - rnd[s].mean() for s in order]
    hi = [np.percentile(rnd[s], 90) - rnd[s].mean() for s in order]
    ax.vlines(x, lo, hi, color=BAND, lw=3.2, zorder=1)
    ax.axhline(0, color=INK2, lw=0.8, zorder=2)
    for group, c, lab in ((False, OUT_C, "never selected"), (True, IN_C, "in a selected federation")):
        idx = [i for i, s in enumerate(order) if (s in sel) == group]
        ax.scatter(x[idx], [d[order[i]] for i in idx], s=16, color=c, edgecolor="white", linewidth=0.6,
                   zorder=3, label=lab)
    out = np.array([d[s] for s in states if s not in sel])
    worst = {arm: np.mean([100 * min(r["per_state_bal_acc"].values()) for r in R[arm]]) for arm in ("pfl", "random", "all")}
    summary[task] = dict(n_selected=len(sel), out_mean=out.mean(), out_min=out.min(), out_max=out.max(),
                         frac_out_ge0=float((out >= 0).mean()), worst=worst,
                         in_mean=float(np.mean([d[s] for s in sel])))
    ax.text(1.0, 1.02, f"never selected: mean {out.mean():+.2f} pt".replace("-", "\u2212"), transform=ax.transAxes, va="bottom",
            ha="right", color=INK2, fontsize=7)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xticks([])
    ax.set_xlim(-1, len(order))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.supylabel("balanced accuracy minus mean of random federations (points)", fontsize=8, color=INK)
for ax in axes[1]:
    ax.set_xlabel("states, sorted by the difference")
h, l = axes[0, 0].get_legend_handles_labels()
import matplotlib.patches as mpatches
h.append(mpatches.Patch(color=BAND, label="random federations, 10th-90th percentile"))
fig.legend(h, [*l, "random federations, 10th-90th percentile"], loc="upper center", ncol=3, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fig.savefig(a.out, bbox_inches="tight")
fig.savefig(a.out.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
for t, s in summary.items():
    print(t, {k: (round(v, 2) if isinstance(v, float) else ({kk: round(vv, 2) for kk, vv in v.items()} if isinstance(v, dict) else v)) for k, v in s.items()})
