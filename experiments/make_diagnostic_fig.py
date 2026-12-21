"""RQ5 figure: the heterogeneity of the client pool estimated from the release (eps1=1) predicts the gain of the
selection over random federations, before any training. Reads results/diagnostic.json (experiments/diagnostic.py).

    python experiments/make_diagnostic_fig.py      # writes ../paper/figures/diagnostic.pdf, prints the statistics
"""
import json
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("results/diagnostic.json"))
DS = [("acs", "ACS (tabular)", "#257de0", "o"), ("celeba", "CelebA", "#f47230", "s"),
      ("cifar10", "CIFAR-10", "#00b894", "^")]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
YMAX = 13.0

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(4.6, 2.9))
recs = [r for r in D.values() if "gain" in r]
for key, lab, c, mk in DS:
    rs = [r for r in recs if r["dataset"].startswith(key)]
    nat = [r for r in rs if r["regime"] == "natural"]
    oth = [r for r in rs if r["regime"] != "natural"]
    ax.scatter([r["het_noisy"] for r in oth], [min(r["gain"], YMAX) for r in oth], s=26, marker=mk, color=c,
               edgecolor="white", linewidth=0.6, zorder=3, label=lab)
    if nat:
        ax.scatter([r["het_noisy"] for r in nat], [r["gain"] for r in nat], s=34, marker=mk, facecolor="white",
                   edgecolor=c, linewidth=1.3, zorder=4, label="ACS, natural state partition")
for r in recs:
    if r["gain"] > YMAX:
        ax.annotate(f"{r['gain']:.1f}", (r["het_noisy"], YMAX), xytext=(4, -2), textcoords="offset points",
                    fontsize=7, color=INK2, va="top")
ax.axhline(0, color=INK2, lw=0.8, zorder=2)
ax.set_xlabel(r"heterogeneity of the client pool estimated from the release, $\tilde U(X,T\mid C)$")
ax.set_ylabel("gain over random federations\n(balanced accuracy, points)")
ax.set_ylim(-1.5, YMAX + 0.5)
ax.grid(color=GRID, lw=0.6)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig("../paper/figures/diagnostic.pdf", bbox_inches="tight")
fig.savefig("../paper/figures/diagnostic.png", dpi=160, bbox_inches="tight")

x = np.array([r["het_noisy"] for r in recs]); y = np.array([r["gain"] for r in recs])
rho, p = spearmanr(x, y)
print(f"n={len(recs)} spearman={rho:.2f} p={p:.1e}")
for th in (0.02, 0.03, 0.05):
    lo = y[x < th]
    print(f"U<{th}: n={lo.size} gain max {lo.max():.2f} mean {lo.mean():.2f} | U>={th}: n={(x >= th).sum()} gain min "
          f"{y[x >= th].min():.2f} median {np.median(y[x >= th]):.2f}")
for key, *_ in DS:
    m = np.array([r["dataset"].startswith(key) for r in recs])
    print(key, "spearman %.2f" % spearmanr(x[m], y[m])[0])
