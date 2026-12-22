"""One-shot client-selection baselines, all returning k client indices (positions in `clients`).

Every baseline selects once, before training, like the PFL, and the selected federation is then
trained with the same FL recipe as every other arm.

  grad_dp    Gradient alignment under DP. Every client releases its mean clipped per-record gradient
             of the loss at the common initial model, with Gaussian noise calibrated so that the
             release is (eps, delta)-DP at the record level (one record changes the clipped sum by at
             most C in L2). The server keeps the k clients whose noisy gradient has the largest cosine
             similarity with the size-weighted mean noisy gradient. This is the one-shot gradient
             metric of the selection literature, with the privacy budget of the PFL release.
  divfl_dp   DivFL (Balakrishnan et al., ICLR 2022) in its one-shot form, on the same DP gradients:
             greedy maximization of the facility-location function
             F(S) = sum_i max_{j in S} -||g_i - g_j||, i.e. a set S whose gradients best represent
             the gradients of all clients. Same privacy cost as grad_dp.
  fedbary    FedBary-style selection (Li et al., 2024): the k clients whose data distribution is
             closest, in Wasserstein distance, to the barycenter of all clients' distributions. We use
             the union of the clients' data as the barycenter and the sliced 2-Wasserstein distance on
             (model inputs, scaled one-hot label). No DP: the distances use the raw records, which is
             the most favorable setting for this baseline.
  gtg        GTG-Shapley (Liu et al., 2022): guided truncated Monte Carlo Shapley values of the
             clients over the first `rounds` FedAvg rounds with all clients, with a server validation
             set drawn from the union training data, then the k clients of largest value. Oracle:
             no DP, and the validation set requires data from every client.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import torch

from . import dp
from .data import TaskData, model_dim, model_inputs
from .fl.models import FlatMLP
from .fl.train import FLConfig, _loss, _per_sample_grads


def _client_tensors(td: TaskData, clients: Sequence[str], device: str):
    sch = td.schema
    X = [torch.as_tensor(model_inputs(sch, td.train[c]), dtype=torch.float32, device=device) for c in clients]
    y = [torch.as_tensor(td.train[c].y, dtype=torch.float32, device=device) for c in clients]
    return X, y


def _net(td: TaskData, cfg: FLConfig) -> FlatMLP:
    n_cls = td.schema.n_classes
    return FlatMLP(cfg.arch, model_dim(td.schema), 1 if n_cls == 2 else n_cls)


# --------------------------------------------------------------------------------------- DP gradients
def dp_gradients(td: TaskData, clients: Sequence[str], cfg: FLConfig, eps: float, delta: float,
                 clip: float = 1.0, seed: int = 0, init_seed: int = 0, chunk: int = 4096) -> Dict:
    """Noisy mean clipped gradients at the common initial model, one (eps, delta)-DP release per
    client (record-level, add/remove neighbors). Returns {"g": [N, P] noisy mean gradients,
    "sigma": noise std of the clipped sum, "n": sizes}."""
    dev = cfg.device
    net = _net(td, cfg)
    theta0 = net.init(torch.Generator(device=dev).manual_seed(init_seed), dev)
    X, y = _client_tensors(td, clients, dev)
    # one Gaussian mechanism of L2 sensitivity `clip`: sigma = clip / mu (exact GDP calibration, M = 1)
    sigma = clip * dp.calibrate_sigma(eps, delta, 1)
    gen = torch.Generator(device=dev).manual_seed(10_000 + seed)
    G = []
    for Xi, yi in zip(X, y):
        s = torch.zeros(net.P, device=dev)
        for a in range(0, len(yi), chunk):
            xb, yb = Xi[a:a + chunk][None], yi[a:a + chunk][None]
            ps = _per_sample_grads(net, theta0[None], xb, yb, torch.ones_like(yb))[0]
            ps = ps * (clip / (ps.norm(dim=-1, keepdim=True) + 1e-12)).clamp(max=1.0)
            s += ps.sum(0)
        s += torch.randn(net.P, generator=gen, device=dev) * sigma
        G.append(s / len(yi))
    return {"g": torch.stack(G).cpu().numpy(), "sigma": sigma, "n": np.array([len(t) for t in y])}


def select_grad_alignment(g: np.ndarray, n: np.ndarray, k: int) -> np.ndarray:
    mean = (n[:, None] * g).sum(0) / n.sum()
    cos = g @ mean / (np.linalg.norm(g, axis=1) * np.linalg.norm(mean) + 1e-12)
    return np.sort(np.argsort(-cos)[:k])


def select_divfl(g: np.ndarray, k: int) -> np.ndarray:
    D = np.linalg.norm(g[:, None, :] - g[None, :, :], axis=-1)       # [N, N]
    S: List[int] = []
    best = np.full(len(g), np.inf)                                   # distance of every client to S
    for _ in range(k):
        # facility location: pick j that most reduces sum_i min_{s in S} D[i, s]
        gain = np.minimum(best[:, None], D).sum(0)
        gain[S] = np.inf
        j = int(np.argmin(gain))
        S.append(j)
        best = np.minimum(best, D[:, j])
    return np.sort(np.array(S))


# --------------------------------------------------------------------------------------- FedBary
def _sliced_w2(A: torch.Tensor, B: torch.Tensor, proj: torch.Tensor, q: int = 256) -> float:
    """Sliced 2-Wasserstein distance between two empirical distributions, through `q` quantiles of
    their 1-D projections (exact for equal-size samples when q = sample size)."""
    t = torch.linspace(0, 1, q, device=A.device)
    qa = torch.quantile(A @ proj, t, dim=0)
    qb = torch.quantile(B @ proj, t, dim=0)
    return float(((qa - qb) ** 2).mean().sqrt())


def select_fedbary(td: TaskData, clients: Sequence[str], k: int, n_proj: int = 256, max_n: int = 5000,
                   label_scale: float = 1.0, seed: int = 0, device: str = "cpu") -> np.ndarray:
    rng = np.random.default_rng(seed)
    sch = td.schema
    K = sch.n_classes

    def feats(c):
        x = model_inputs(sch, td.train[c])
        yy = np.eye(K, dtype=np.float32)[td.train[c].y] * label_scale
        z = np.concatenate([x, yy], 1)
        if len(z) > max_n:
            z = z[rng.choice(len(z), max_n, replace=False)]
        return torch.as_tensor(z, device=device)

    Z = [feats(c) for c in clients]
    # barycenter proxy: the union of the clients' data, subsampled in proportion to client sizes
    sizes = np.array([len(td.train[c].y) for c in clients], dtype=float)
    take = np.maximum(1, np.round(max_n * 4 * sizes / sizes.sum()).astype(int))
    U = torch.cat([z[torch.as_tensor(rng.choice(len(z), min(t, len(z)), replace=False), device=device)]
                   for z, t in zip(Z, take)])
    g = torch.Generator(device=device).manual_seed(seed)
    proj = torch.randn(U.shape[1], n_proj, generator=g, device=device)
    proj = proj / proj.norm(dim=0, keepdim=True)
    d = np.array([_sliced_w2(z, U, proj) for z in Z])
    return np.sort(np.argsort(d)[:k]), d


# --------------------------------------------------------------------------------------- GTG-Shapley
def _local_updates(net, x, X, y, cfg: FLConfig, gen) -> torch.Tensor:
    """K local SGD steps of every client from the global model x (no DP). Returns deltas [N, P]."""
    out = []
    for Xi, yi in zip(X, y):
        th = x.clone()
        for _ in range(cfg.local_steps):
            idx = torch.randint(len(yi), (cfg.batch,), generator=gen, device=x.device)
            t = th.detach().requires_grad_(True)
            l = _loss(net, net.forward(t[None], Xi[idx][None]), yi[idx][None]).mean()
            (gr,) = torch.autograd.grad(l, t)
            th = th.detach() - cfg.lr * gr
        out.append(th - x)
    return torch.stack(out)


def select_gtg(td: TaskData, clients: Sequence[str], k: int, cfg: FLConfig, rounds: int = 5,
               perms: int = 50, val_frac: float = 0.05, max_val: int = 20000, eps_trunc: float = 1e-3,
               seed: int = 0) -> np.ndarray:
    """GTG-Shapley over the first `rounds` FedAvg rounds with all clients (utility = minus the
    validation loss of the aggregated model). Guided sampling: permutation p starts with client
    p mod N, so every client is first equally often. Within-round truncation: once the utility of
    the prefix is within eps_trunc of the utility of the full set, the remaining marginals are 0.
    Between-round truncation: a round whose full-set gain is below eps_trunc is skipped."""
    dev = cfg.device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    net = _net(td, cfg)
    x = net.init(torch.Generator(device=dev).manual_seed(seed), dev)
    X, y = _client_tensors(td, clients, dev)
    N = len(clients)
    n = torch.tensor([len(t) for t in y], dtype=torch.float32, device=dev)
    # server validation set drawn from the union training data (oracle access)
    vx, vy = [], []
    for Xi, yi in zip(X, y):
        m = max(1, int(val_frac * len(yi)))
        idx = torch.as_tensor(rng.choice(len(yi), m, replace=False), device=dev)
        vx.append(Xi[idx]); vy.append(yi[idx])
    Xv, yv = torch.cat(vx), torch.cat(vy)
    if len(yv) > max_val:
        idx = torch.as_tensor(rng.choice(len(yv), max_val, replace=False), device=dev)
        Xv, yv = Xv[idx], yv[idx]

    def util(theta):
        with torch.no_grad():
            return -float(_loss(net, net.forward(theta[None], Xv[None]), yv[None]).mean())

    sv = np.zeros(N)
    for r in range(rounds):
        D = _local_updates(net, x, X, y, cfg, gen)
        def model(S):
            if len(S) == 0:
                return x
            w = n[S] / n[S].sum()
            return x + (w[:, None] * D[S]).sum(0)
        u0, uN = util(x), util(model(list(range(N))))
        if abs(uN - u0) >= eps_trunc:
            phi = np.zeros(N)
            for p in range(perms):
                order = list(rng.permutation(N))
                first = p % N
                order.remove(first); order = [first] + order
                prev, S = u0, []
                for c in order:
                    if abs(uN - prev) < eps_trunc:
                        break
                    S.append(c)
                    cur = util(model(S))
                    phi[c] += cur - prev
                    prev = cur
            sv += phi / perms
        x = model(list(range(N)))
    return np.sort(np.argsort(-sv)[:k]), sv


# ---------------------------------------------------------------------------
# Label counts: the simplest credible selection
# ---------------------------------------------------------------------------
class LabelCoverage:
    """Label-count selection. Every client releases only its label counts with the Gaussian mechanism
    (one table of n_classes cells, L2 sensitivity 1 under add/remove, hence far less noise than the
    PFL release at the same (eps, delta)), and the server keeps the federation whose label distribution
    covers the population's best, min_W KL(P_all(T) || P~_W(T)) with the same Krichevsky-Trofimov
    smoothing as the representativeness term of the PFL. Callable on [B, k] index arrays, so that it
    runs with fedsel.search."""

    def __init__(self, y_by_client: Sequence[np.ndarray], n_classes: int, eps: float, delta: float,
                 seed: int, exact: bool = False):
        counts = np.stack([np.bincount(y, minlength=n_classes) for y in y_by_client]).astype(np.float64)
        self.sigma = 0.0 if exact else dp.calibrate_sigma(eps, delta, 1)
        rng = np.random.default_rng(seed)
        self.noisy = counts + self.sigma * rng.standard_normal(counts.shape)
        tot = np.clip(self.noisy.sum(0), 0, None)
        self.q = torch.as_tensor(tot / tot.sum(), dtype=torch.float64)
        self.V = torch.as_tensor(self.noisy, dtype=torch.float64)

    def __call__(self, subsets, batch: int = 65536) -> np.ndarray:
        from .mi import project_simplex
        S = torch.as_tensor(np.asarray(subsets), dtype=torch.long)
        out = []
        for i in range(0, len(S), batch):
            c = self.V[S[i:i + batch]].sum(1)
            c = project_simplex(c) if self.sigma > 0 else c
            p = (c + 0.5) / (c.sum(-1, keepdim=True) + 0.5 * c.shape[-1])
            q = self.q.expand_as(p)
            out.append(torch.where(q > 0, q * (torch.log(q.clamp_min(1e-300)) - torch.log(p)), 0 * q).sum(-1))
        return torch.cat(out).numpy()
