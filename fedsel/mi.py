"""Entropy and mutual information from noisy contingency tables (batched, torch).

All functions take count tables of shape [B, dx, dy] (or [B, d] for entropies),
where every cell carries independent Gaussian noise of variance s2 (s2 = k sigma^2
for the union of k clients), and return tensors of shape [B]. Natural logs.

Notation (n = sum of the table, p = c / n):
  gradient of H w.r.t. the counts     dH/dc_j   = -(H + log p_j) / n
  Hessian of H                         d2H/dc_j dc_l = (2H + log p_j + log p_l + 1) / n^2
                                                        - delta_jl / (n^2 p_j)
  gradient of I(X;Y) w.r.t. joint     dI/dc_xy  = (PMI_xy - I) / n,
                                         PMI_xy = log p_xy / (p_x p_y).
Second-order bias of the plug-in entropy of a table whose cells carry independent
noise of variance m s2 (m = 1 for a joint table, m = |Y| for the X-marginal of an
|X| x |Y| table, because each marginal cell sums |Y| independent noisy cells):
  E[H(c + xi)] - H(c) ~= (m s2 / 2 n^2) [ 2 sum_j log p_j + 2 d H + d - sum_j 1/p_j ].
Linearised variance of the plug-in MI:
  Var[I] ~= (s2 / n^2) sum_xy (PMI_xy - I)^2.
These are the formulas of Prop. 2 in the paper and are checked by Monte Carlo in
tests/test_mi.py.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

_TINY = 1e-300


# ---------------------------------------------------------------------------
# Post-processing of noisy tables
# ---------------------------------------------------------------------------

def project_simplex(x: torch.Tensor, s: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Euclidean projection of each row of x [B, d] onto {y >= 0, sum y = s}.
    Default s = row sum of x, clamped to be positive (Duchi et al. 2008)."""
    if s is None:
        s = x.sum(-1)
    s = s.clamp_min(1e-12)
    u, _ = torch.sort(x, dim=-1, descending=True)
    css = torch.cumsum(u, dim=-1) - s.unsqueeze(-1)
    ind = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    cond = (u - css / ind) > 0
    rho = cond.to(x.dtype).cumsum(-1).argmax(-1, keepdim=True)  # last True (cond is a prefix)
    theta = css.gather(-1, rho) / (rho + 1).to(x.dtype)
    return (x - theta).clamp_min(0.0)


def denoise(c: torch.Tensor, s: float | torch.Tensor, threshold: float = 0.0) -> torch.Tensor:
    """c: noisy tables [B, ...]. threshold = 0 -> simplex projection (keeps the noisy
    total). threshold t > 0 -> cells below t*s are set to zero (hard thresholding)."""
    shape = c.shape
    flat = c.reshape(shape[0], -1)
    if threshold > 0:
        s = torch.as_tensor(s, dtype=c.dtype, device=c.device)
        if s.dim() == 1:
            s = s.unsqueeze(-1)
        out = torch.where(flat >= threshold * s, flat, torch.zeros_like(flat))
    else:
        out = project_simplex(flat)
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Plug-in quantities
# ---------------------------------------------------------------------------

def _plogp(p: torch.Tensor) -> torch.Tensor:
    return torch.where(p > 0, p * torch.log(p.clamp_min(_TINY)), torch.zeros_like(p))


def entropy(c: torch.Tensor) -> torch.Tensor:
    """Plug-in entropy of count vectors c [B, d]."""
    n = c.sum(-1, keepdim=True).clamp_min(_TINY)
    return -_plogp(c / n).sum(-1)


def mutual_information(c: torch.Tensor) -> torch.Tensor:
    """Plug-in I(X;Y) from joint count tables c [B, dx, dy]."""
    B = c.shape[0]
    return entropy(c.sum(-1)) + entropy(c.sum(-2)) - entropy(c.reshape(B, -1))


def pmi(c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """PMI table (0 on empty cells) and support mask of a joint table [B, dx, dy]."""
    n = c.sum((-1, -2), keepdim=True).clamp_min(_TINY)
    p = c / n
    px, py = p.sum(-1, keepdim=True), p.sum(-2, keepdim=True)
    mask = p > 0
    val = torch.log(p.clamp_min(_TINY)) - torch.log((px * py).clamp_min(_TINY))
    return torch.where(mask, val, torch.zeros_like(val)), mask


# ---------------------------------------------------------------------------
# Noise propagation (Prop. 2)
# ---------------------------------------------------------------------------

def entropy_bias(c: torch.Tensor, s2: float | torch.Tensor, mult: float = 1.0) -> torch.Tensor:
    """Second-order bias of the plug-in entropy of c [B, d] when each cell carries noise
    of variance mult*s2. Evaluated on the support of c (empty cells are skipped)."""
    n = c.sum(-1).clamp_min(_TINY)
    p = c / n.unsqueeze(-1)
    mask = p > 0
    H = -_plogp(p).sum(-1)
    d = mask.sum(-1).to(c.dtype)
    slog = torch.where(mask, torch.log(p.clamp_min(_TINY)), torch.zeros_like(p)).sum(-1)
    sinv = torch.where(mask, 1.0 / p.clamp_min(_TINY), torch.zeros_like(p)).sum(-1)
    s2 = torch.as_tensor(s2, dtype=c.dtype, device=c.device)
    return mult * s2 / (2 * n ** 2) * (2 * slog + 2 * d * H + d - sinv)


def mi_bias(c: torch.Tensor, s2: float | torch.Tensor) -> torch.Tensor:
    """Second-order bias of the plug-in MI of joint tables c [B, dx, dy]."""
    B, dx, dy = c.shape
    return (entropy_bias(c.sum(-1), s2, mult=dy) + entropy_bias(c.sum(-2), s2, mult=dx)
            - entropy_bias(c.reshape(B, -1), s2, mult=1.0))


def mi_grad_sqnorm(c: torch.Tensor) -> torch.Tensor:
    """||dI/dc||^2 = sum_xy (PMI_xy - I)^2 / n^2 (support of c only)."""
    n = c.sum((-1, -2)).clamp_min(_TINY)
    P, mask = pmi(c)
    I = mutual_information(c)
    g = torch.where(mask, P - I[:, None, None], torch.zeros_like(P))
    return (g ** 2).sum((-1, -2)) / n ** 2


def mi_grad(c: torch.Tensor) -> torch.Tensor:
    """dI/dc as a table [B, dx, dy] (support of c only)."""
    n = c.sum((-1, -2)).clamp_min(_TINY)
    P, mask = pmi(c)
    I = mutual_information(c)
    g = torch.where(mask, P - I[:, None, None], torch.zeros_like(P))
    return g / n[:, None, None]


def mi_std(c: torch.Tensor, s2: float | torch.Tensor) -> torch.Tensor:
    s2 = torch.as_tensor(s2, dtype=c.dtype, device=c.device)
    return torch.sqrt(s2 * mi_grad_sqnorm(c))


def estimate_mi(c_noisy: torch.Tensor, s2: float | torch.Tensor, threshold: float = 0.0,
                bias_correct: bool = True) -> torch.Tensor:
    """Full estimator used by the objective: denoise -> plug-in MI -> minus estimated bias."""
    s = torch.sqrt(torch.as_tensor(s2, dtype=c_noisy.dtype, device=c_noisy.device))
    c = denoise(c_noisy, s, threshold)
    I = mutual_information(c)
    if bias_correct and float(torch.as_tensor(s2).max()) > 0:
        I = I - mi_bias(c, s2)
    return I


def estimate_entropy(c_noisy: torch.Tensor, s2: float | torch.Tensor, threshold: float = 0.0,
                     bias_correct: bool = True) -> torch.Tensor:
    s = torch.sqrt(torch.as_tensor(s2, dtype=c_noisy.dtype, device=c_noisy.device))
    c = denoise(c_noisy, s, threshold)
    flat = c.reshape(c.shape[0], -1)
    H = entropy(flat)
    if bias_correct and float(torch.as_tensor(s2).max()) > 0:
        H = H - entropy_bias(flat, s2)
    return H
