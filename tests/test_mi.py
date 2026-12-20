import numpy as np
import torch
from sklearn.metrics import mutual_info_score
from fedsel import mi as M

D = torch.float64


def test_mi_matches_sklearn():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 5, 5000), rng.integers(0, 3, 5000)
    y = np.where(rng.random(5000) < 0.3, x % 3, y)
    c = np.zeros((5, 3)); np.add.at(c, (x, y), 1)
    assert abs(M.mutual_information(torch.tensor(c, dtype=D)[None]).item() - mutual_info_score(x, y)) < 1e-10


def test_projection_properties():
    torch.manual_seed(0)
    x = torch.randn(100, 30, dtype=D) * 3 + 1
    p = M.project_simplex(x)
    assert (p >= 0).all()
    assert torch.allclose(p.sum(-1), x.sum(-1).clamp_min(1e-12), atol=1e-8)
    pos = x.abs() + 1
    assert torch.allclose(M.project_simplex(pos), pos)       # identity on the positive orthant


def test_linearised_std_matches_monte_carlo():
    torch.manual_seed(1)
    p = torch.distributions.Dirichlet(torch.ones(12, dtype=D) * 2).sample()
    c = (p * 1e5).reshape(1, 4, 3)
    s = 30.0
    noisy = c + s * torch.randn(20000, 4, 3, dtype=D)
    est = M.mutual_information(M.denoise(noisy, s))
    pred = M.mi_std(c, s * s).item()
    assert abs(est.std().item() / pred - 1) < 0.05


def test_second_order_bias_in_high_snr():
    torch.manual_seed(2)
    p = torch.distributions.Dirichlet(torch.ones(10, dtype=D) * 5).sample()
    c = (p * 2e4).reshape(1, 5, 2)
    s = 40.0
    noisy = c + s * torch.randn(200000, 5, 2, dtype=D)
    bias_mc = (M.mutual_information(M.denoise(noisy, s)).mean() - M.mutual_information(c)).item()
    bias_pred = M.mi_bias(c, s * s).item()
    assert abs(bias_mc - bias_pred) < 0.25 * abs(bias_pred) + 2e-5
