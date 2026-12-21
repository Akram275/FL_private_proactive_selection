"""Privacy accounting for the contingency-table release.

A client releases M pairwise contingency tables over fixed public domains, each
perturbed with i.i.d. N(0, sigma^2) noise on every cell. Under add/remove
adjacency, one record changes exactly one cell of every table by 1, so the whole
release is a single Gaussian mechanism with L2 sensitivity sqrt(M). It is
therefore exactly mu-GDP with mu = sqrt(M)/sigma (Dong, Roth & Su 2022), and its
(eps, delta) profile is the analytic Gaussian curve (Balle & Wang 2018):

    delta(eps) = Phi(-eps/mu + mu/2) - e^eps Phi(-eps/mu - mu/2).

`calibrate_sigma(..., method="analytic")` inverts this curve exactly. The RDP
closed form used in the original submission is kept for comparison only.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def delta_of_eps(mu: float, eps: float) -> float:
    """Exact delta(eps) of a mu-GDP mechanism (tight for the Gaussian mechanism)."""
    if mu <= 0:
        return 0.0
    return float(norm.cdf(-eps / mu + mu / 2) - math.exp(eps) * norm.cdf(-eps / mu - mu / 2))


def eps_of_delta(mu: float, delta: float) -> float:
    if mu <= 0:
        return 0.0
    if delta_of_eps(mu, 0.0) <= delta:
        return 0.0
    hi = 1.0
    while delta_of_eps(mu, hi) > delta:
        hi *= 2
    return float(brentq(lambda e: delta_of_eps(mu, e) - delta, 0.0, hi, xtol=1e-12))


def mu_for(eps: float, delta: float) -> float:
    """Largest mu such that mu-GDP implies (eps, delta)-DP."""
    if math.isinf(eps):
        return math.inf
    hi = 1.0
    while delta_of_eps(hi, eps) < delta:
        hi *= 2
    return float(brentq(lambda m: delta_of_eps(m, eps) - delta, 1e-9, hi, xtol=1e-12))


def sigma_rdp(eps: float, delta: float, M: int) -> float:
    """Closed form of the original submission (Mironov 2017 conversion). Looser."""
    B = math.log(1.0 / delta)
    return (math.sqrt(2 * M * B) + math.sqrt(2 * M * (B + eps))) / (2 * eps)


def calibrate_sigma(eps: float, delta: float, M: int, method: str = "analytic") -> float:
    """Per-cell noise std so that releasing M tables is (eps, delta)-DP."""
    if math.isinf(eps):
        return 0.0
    if method == "analytic":
        return math.sqrt(M) / mu_for(eps, delta)
    if method == "rdp":
        return sigma_rdp(eps, delta, M)
    raise ValueError(method)


def gdp_mu(sigma: float, M: int) -> float:
    return math.inf if sigma == 0 else math.sqrt(M) / sigma


# ---------------------------------------------------------------------------
# Membership inference: the optimal attack against the release is known exactly
# ---------------------------------------------------------------------------

def tradeoff_tpr(mu: float, fpr: np.ndarray) -> np.ndarray:
    """Power of the most powerful test at level fpr against a mu-GDP release:
    TPR = Phi(Phi^{-1}(fpr) + mu). Any membership-inference attack is below this curve."""
    fpr = np.asarray(fpr, dtype=float)
    if math.isinf(mu):
        return np.ones_like(fpr)
    return norm.cdf(norm.ppf(fpr) + mu)


def optimal_auc(mu: float) -> float:
    """AUC of the Neyman-Pearson likelihood-ratio attack: Phi(mu / sqrt(2))."""
    return 1.0 if math.isinf(mu) else float(norm.cdf(mu / math.sqrt(2)))


def max_advantage(mu: float) -> float:
    """max_fpr (TPR - FPR) = 2 Phi(mu/2) - 1."""
    return 1.0 if math.isinf(mu) else float(2 * norm.cdf(mu / 2) - 1)


# ---------------------------------------------------------------------------
# End-to-end composition with DP federated training (phase 3)
# ---------------------------------------------------------------------------

def compose_with_dpsgd(mu_selection: float, noise_multiplier: float, sampling_rate: float,
                       steps: int, delta: float) -> float:
    """Epsilon (at delta) of [selection release] followed by DP-SGD, via a PLD accountant.

    The selection release is a Gaussian mechanism with mu = sqrt(M)/sigma, which is
    represented as GaussianDpEvent(noise_multiplier = 1/mu)."""
    import dp_accounting as dpa

    events = []
    if mu_selection > 0:
        events.append(dpa.GaussianDpEvent(noise_multiplier=1.0 / mu_selection))
    if steps > 0:
        events.append(dpa.SelfComposedDpEvent(
            dpa.PoissonSampledDpEvent(sampling_rate, dpa.GaussianDpEvent(noise_multiplier)), steps))
    acc = dpa.pld.PLDAccountant()
    acc.compose(dpa.ComposedDpEvent(events))
    return float(acc.get_epsilon(delta))


def dpsgd_eps(noise_multiplier: float, sampling_rate: float, steps: int, delta: float) -> float:
    """Epsilon (at delta) of DP-SGD alone (Poisson sampling, Gaussian noise), PLD accounting."""
    return compose_with_dpsgd(0.0, noise_multiplier, sampling_rate, steps, delta)


def dpsgd_noise_for(eps: float, delta: float, sampling_rate: float, steps: int, tol: float = 0.01) -> float:
    """Smallest noise multiplier (up to a relative tolerance tol) such that DP-SGD is (eps, delta)-DP under PLD
    accounting. Bisection on log(noise), the returned value always satisfies the target."""
    lo, hi = 0.3, 1.0
    while dpsgd_eps(hi, sampling_rate, steps, delta) > eps:
        lo, hi = hi, 2 * hi
    if dpsgd_eps(lo, sampling_rate, steps, delta) <= eps:
        return lo
    while hi / lo > 1 + tol:
        mid = math.sqrt(lo * hi)
        if dpsgd_eps(mid, sampling_rate, steps, delta) > eps:
            lo = mid
        else:
            hi = mid
    return hi


def report(eps: float, delta: float, M: int) -> dict:
    s_a = calibrate_sigma(eps, delta, M, "analytic")
    s_r = calibrate_sigma(eps, delta, M, "rdp")
    mu = gdp_mu(s_a, M)
    return {"eps": eps, "delta": delta, "M": M, "sigma_analytic": s_a, "sigma_rdp": s_r,
            "noise_saving": 1 - s_a / s_r if s_r else 0.0, "mu": mu,
            "optimal_auc": optimal_auc(mu), "tpr_at_1pct": float(tradeoff_tpr(mu, 0.01)),
            "max_advantage": max_advantage(mu)}
