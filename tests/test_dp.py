import math
import numpy as np
from scipy.stats import norm
from fedsel import dp


def test_rdp_matches_submission():
    assert abs(dp.calibrate_sigma(1.0, 1e-5, 55, "rdp") - 36.34) < 0.01


def test_analytic_is_tight_and_smaller():
    s = dp.calibrate_sigma(1.0, 1e-5, 55)
    assert abs(s - 27.67) < 0.01
    mu = dp.gdp_mu(s, 55)
    assert abs(dp.delta_of_eps(mu, 1.0) - 1e-5) < 1e-9
    assert s < dp.calibrate_sigma(1.0, 1e-5, 55, "rdp")


def test_eps_delta_roundtrip():
    for mu in [0.1, 0.5, 1.0, 3.0]:
        e = dp.eps_of_delta(mu, 1e-5)
        assert abs(dp.delta_of_eps(mu, e) - 1e-5) < 1e-9


def test_optimal_attack_matches_monte_carlo():
    # LRT between N(0, s^2 I) and N(1 * sqrt(M)/... ) reduces to 1-D shift mu
    rng = np.random.default_rng(0)
    mu = 0.6
    out = rng.normal(0, 1, 200000)
    inn = rng.normal(mu, 1, 200000)
    auc_mc = (inn[:, None][:2000] > out[None, :2000]).mean()
    assert abs(auc_mc - dp.optimal_auc(mu)) < 0.01
    thr = np.quantile(out, 0.99)
    assert abs((inn > thr).mean() - dp.tradeoff_tpr(mu, 0.01)) < 0.005


def test_composition_monotone():
    mu = dp.gdp_mu(dp.calibrate_sigma(1.0, 1e-5, 55), 55)
    e0 = dp.compose_with_dpsgd(mu, 1.0, 0.01, 0, 1e-5)
    e1 = dp.compose_with_dpsgd(mu, 1.0, 0.01, 1000, 1e-5)
    assert abs(e0 - 1.0) < 0.02 and e1 > e0
