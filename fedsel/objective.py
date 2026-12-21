"""Potential Federation Loss (PFL) with a heterogeneity term.

For a candidate federation W (a set of clients), the server sums the clients' noisy
tables, projects every union table onto the simplex, and evaluates

  PFL(W) = - w_rel  * mean_{X}     I_W(X; T)            (predictive relevance)
           + w_red  * mean_{X<X'}  I_W(X; X')           (feature redundancy)
           + w_dir  * mean_{S}     I_W(S; T)            (direct bias)
           + w_prx  * mean_{S, X}  I_W(S; X)            (proxy bias)
           + w_het  * mean_{X}     I_W(C; X, T) / H_W(X, T)   (heterogeneity, normalized JSD)
           + w_rep  * mean_{X}     KL(P_all(X,T) || P~_W(X,T))  (representativeness, coverage)

with X ranging over the non-sensitive released features, S over the sensitive
attributes, T the label and C the client index inside W. All weights default to 1,
and every term is a *mean* over its pairs, so that the terms live on
the same scale whatever the number of features (the fitted weights of the original
submission are dropped).

Heterogeneity. With client weights pi_i = n_i / n_W,

  I_W(C; X, T) = H_W(X, T) - sum_i pi_i H_i(X, T)
               = JSD_pi( P_i(X,T) : i in W )
               = I_W(C; X) + I_W(C; T | X),

i.e. the size-weighted generalized Jensen-Shannon divergence between the clients'
joint distributions, which splits into covariate shift and concept shift. Two
federations with the same pooled tables but different partitions receive the same
value of every other term but different heterogeneity (NDSS review D, W1). The
per-client entropies are computed once from each client's own noisy (X, T) table.

With het_norm="entropy" (default) each pair's JSD is divided by H_W(X, T), i.e. the
heterogeneity is Theil's uncertainty coefficient U(X,T | C), the fraction of the
federation's (X, T) uncertainty explained by client identity, in [0, 1]. The raw JSD grows
with the number of label classes (up to log k), and on CIFAR-10 with Dirichlet 0.1 label
skew it outweighs the representativeness term, so the selection prefers homogeneous
federations that miss classes. het_norm="none" recovers the raw JSD.

Representativeness direction. rep_dir="reverse" (default, frozen 2026-12-21) is the coverage
form below. rep_dir="forward" is KL(P_W || P_all), kept for the ablation, which
charges only log(1/(1-q)) for a federation that misses a cell of population mass q.
rep_dir="reverse" is the coverage form KL(P_all || P~_W) with Krichevsky-Trofimov smoothing of
the union counts, which grows like q log(q n_W) for a missed cell and therefore keeps clients
that hold the only records of a part of the population (outlier clients, 1-class partitions).

Representativeness. The bias and heterogeneity terms are dependence measures, which a
federation with a (nearly) constant label minimises trivially. Under strong label skew
(Dirichlet alpha = 0.1 on ACSIncome) the objective without this term selects a
federation with 99% positive labels. KL(P_W || P_all), with P_all the pooled noisy
tables of all candidates, anchors the federation to the population it should serve.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from . import mi as M
from .domains import TaskSchema
from .tables import Release

TERMS = ("rel", "red", "dir", "prx", "het", "rep")
SIGNS = {"rel": -1.0, "red": 1.0, "dir": 1.0, "prx": 1.0, "het": 1.0, "rep": 1.0}


@dataclass
class Weights:
    rel: float = 1.0
    red: float = 1.0
    dir: float = 1.0
    prx: float = 1.0
    het: float = 1.0
    rep: float = 1.0

    def as_dict(self) -> Dict[str, float]:
        return {t: getattr(self, t) for t in TERMS}


class Objective:
    def __init__(self, release: Release, schema: TaskSchema, weights: Optional[Weights] = None,
                 use_exact: bool = False, device: str = "cpu", dtype=torch.float64,
                 client_entropy: str = "plugin", boot_reps: int = 50, boot_seed: int = 0,
                 het_norm: str = "entropy", rep_dir: str = "reverse"):
        if het_norm not in ("entropy", "none"):
            raise ValueError(f"het_norm must be 'entropy' or 'none', got {het_norm!r}")
        if rep_dir not in ("forward", "reverse"):
            raise ValueError(f"rep_dir must be 'forward' or 'reverse', got {rep_dir!r}")
        self.het_norm, self.rep_dir = het_norm, rep_dir
        self.release, self.schema = release, schema
        self.w = weights or Weights()
        self.device, self.dtype = device, dtype
        self.lay = release.layout
        vec = release.exact if use_exact else release.noisy
        if vec is None:
            raise ValueError("exact tables were not kept in this release")
        self.sigma = 0.0 if use_exact else float(release.sigma)
        self.V = torch.as_tensor(vec, dtype=dtype, device=device)            # [N, D]
        self.N = self.V.shape[0]

        names, T = self.lay.names, schema.target
        S, X = list(schema.sensitive), schema.non_sensitive
        idx = self.lay.index
        have = {(names[a], names[b]) for a, b in self.lay.pairs}
        red_pairs = [(a, b) for a, b in combinations(X, 2) if (a, b) in have or (b, a) in have]
        self.groups: Dict[str, List[int]] = {
            "rel": [idx(x, T) for x in X],
            "red": [idx(a, b) for a, b in red_pairs],
            "dir": [idx(s, T) for s in S],
            "prx": [idx(s, x) for s in S for x in X],
        }
        self.het_tables = [idx(x, T) for x in X]      # (X, T) tables of the JSD / rep terms
        self.needed = sorted(set(sum(self.groups.values(), [])) | set(self.het_tables))

        # per-client quantities (post-processing of each client's own release)
        self.n_hat = self.V.sum(-1) / self.lay.M                              # [N]
        self.client_entropy, self.boot_reps, self.boot_seed = client_entropy, boot_reps, boot_seed
        self.H_client = self._client_entropies(self.V, precompute=True)       # [N, |X|]
        self.P_all = self._joint_xt(self.V.sum(0, keepdim=True))              # list of [1, dx*dt]

    # ------------------------------------------------------------------
    def _table(self, agg: torch.Tensor, m: int) -> torch.Tensor:
        o = int(self.lay.offsets[m]); da, db = self.lay.shapes[m]
        return agg[..., o:o + da * db].reshape(*agg.shape[:-1], da, db)

    def _denoised(self, agg: torch.Tensor, m: int) -> torch.Tensor:
        c = self._table(agg, m)
        B = c.shape[0]
        return M.project_simplex(c.reshape(B, -1)).reshape(c.shape) if self.sigma > 0 else c

    def _client_entropies(self, V: torch.Tensor, precompute: bool = False) -> torch.Tensor:
        """Per-client plug-in entropies of the (X, T) tables. With client_entropy="boot"
        (precomputation only) the parametric-bootstrap bias correction 2 H(c) - E H(c + xi*)
        is applied, xi* ~ N(0, sigma^2), which removes most of the upward bias that noise
        adds to the entropies of small clients (Sec. 6.3)."""
        H = torch.stack([M.entropy(self._denoised(V, m).reshape(V.shape[0], -1))
                         for m in self.het_tables], dim=1)
        if precompute and self.client_entropy == "boot" and self.sigma > 0:
            g = torch.Generator(device=V.device).manual_seed(self.boot_seed)
            acc = torch.zeros_like(H)
            for _ in range(self.boot_reps):
                cols = []
                for m in self.het_tables:
                    c = self._denoised(V, m).reshape(V.shape[0], -1)
                    xi = torch.randn(c.shape, generator=g, dtype=c.dtype, device=c.device)
                    cols.append(M.entropy(M.project_simplex(c + self.sigma * xi)))
                acc += torch.stack(cols, 1)
            H = 2 * H - acc / self.boot_reps
        return H

    def _joint_xt(self, agg: torch.Tensor) -> List[torch.Tensor]:
        out = []
        for m in self.het_tables:
            c = self._denoised(agg, m).reshape(agg.shape[0], -1)
            out.append(c / c.sum(-1, keepdim=True).clamp_min(1e-300))
        return out

    # ------------------------------------------------------------------
    def terms_from_vectors(self, Vs: torch.Tensor, n_hat: Optional[torch.Tensor] = None,
                           H_cl: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Vs: [B, k, D] client vectors of B candidate federations -> dict of [B] tensors.
        When n_hat / H_cl are None they are recomputed from Vs (differentiable path)."""
        B, k, D = Vs.shape
        agg = Vs.sum(1)
        if n_hat is None:
            n_hat = Vs.sum(-1) / self.lay.M                                    # [B, k]
        if H_cl is None and self.w.het != 0:
            H_cl = self._client_entropies(Vs.reshape(B * k, D)).reshape(B, k, -1)
        cache: Dict[int, torch.Tensor] = {m: self._denoised(agg, m) for m in self.needed}
        out: Dict[str, torch.Tensor] = {}
        for g, ms in self.groups.items():
            if ms and getattr(self.w, g) != 0:  # an empty group (e.g. "red" with targeted pairs) is 0
                out[g] = torch.stack([M.mutual_information(cache[m]) for m in ms], 1).mean(1)
            else:
                out[g] = torch.zeros(B, dtype=Vs.dtype, device=Vs.device)
        if self.w.het != 0:
            H_W = torch.stack([M.entropy(cache[m].reshape(B, -1)) for m in self.het_tables], 1)
            pi = n_hat / n_hat.sum(1, keepdim=True)
            jsd = H_W - (pi.unsqueeze(-1) * H_cl).sum(1)                       # [B, |X|]
            if self.het_norm == "entropy":
                jsd = jsd / H_W.clamp_min(1e-12)
            out["het"] = jsd.mean(1)
        else:
            out["het"] = torch.zeros(B, dtype=Vs.dtype, device=Vs.device)
        if self.w.rep != 0:
            kl = []
            for j, m in enumerate(self.het_tables):
                c = cache[m].reshape(B, -1)
                q = self.P_all[j]
                if self.rep_dir == "forward":     # KL(P_W || P_all)
                    p = c / c.sum(-1, keepdim=True).clamp_min(1e-300)
                    kl.append(torch.where(p > 0, p * (torch.log(p.clamp_min(1e-300))
                                                      - torch.log(q.clamp_min(1e-300))), 0 * p).sum(-1))
                else:                             # KL(P_all || P~_W), Krichevsky-Trofimov smoothing
                    p = (c + 0.5) / (c.sum(-1, keepdim=True) + 0.5 * c.shape[-1])
                    q = q.expand_as(p)
                    kl.append(torch.where(q > 0, q * (torch.log(q.clamp_min(1e-300))
                                                      - torch.log(p)), 0 * q).sum(-1))
            out["rep"] = torch.stack(kl, 1).mean(1)
        else:
            out["rep"] = torch.zeros(B, dtype=Vs.dtype, device=Vs.device)
        w = self.w.as_dict()
        out["pfl"] = sum(SIGNS[t] * w[t] * out[t] for t in TERMS)
        return out

    @torch.no_grad()
    def terms(self, subsets, batch: int = 2048) -> Dict[str, np.ndarray]:
        subsets = torch.as_tensor(np.asarray(subsets), dtype=torch.long, device=self.device)
        if subsets.dim() == 1:
            subsets = subsets[None]
        res: Dict[str, List[np.ndarray]] = {}
        for i in range(0, subsets.shape[0], batch):
            s = subsets[i:i + batch]
            t = self.terms_from_vectors(self.V[s], self.n_hat[s], self.H_client[s])
            for key, v in t.items():
                res.setdefault(key, []).append(v.cpu().numpy())
        return {key: np.concatenate(v) for key, v in res.items()}

    def __call__(self, subsets, batch: int = 2048) -> np.ndarray:
        return self.terms(subsets, batch)["pfl"]

    # ------------------------------------------------------------------
    # Noise propagation (Prop. 3): linearised std of PFL(W) and of a swap decision
    # ------------------------------------------------------------------
    def _jacobian(self, subset: Sequence[int], at: Optional[torch.Tensor] = None) -> torch.Tensor:
        """d PFL(W) / d v_i for every client i in W, evaluated at the current tables
        (or at `at`, e.g. the exact tables). Returns [k, D]."""
        base = self.V if at is None else at
        Vs = base[torch.as_tensor(list(subset), device=self.device)].clone().unsqueeze(0)
        Vs.requires_grad_(True)
        val = self.terms_from_vectors(Vs)["pfl"].sum()
        (g,) = torch.autograd.grad(val, Vs)
        return g[0]

    def noise_std(self, subset: Sequence[int], at: Optional[torch.Tensor] = None) -> float:
        """sqrt( sigma^2 sum_{i in W} ||dPFL/dv_i||^2 ). Includes the client-specific
        gradients of the heterogeneity term and of n_hat."""
        J = self._jacobian(subset, at)
        return float(self.release.sigma * torch.sqrt((J ** 2).sum()))

    def swap_std(self, W: Sequence[int], W2: Sequence[int], at: Optional[torch.Tensor] = None) -> float:
        """Std of PFL(W2) - PFL(W) under the release noise, both evaluated on the same
        noisy tables: sigma^2 sum_{i in W u W2} ||J_i(W2) - J_i(W)||^2, J_i = 0 outside."""
        J1, J2 = self._jacobian(W, at), self._jacobian(W2, at)
        D = self.V.shape[1]
        acc: Dict[int, torch.Tensor] = {}
        for i, c in enumerate(W):
            acc[c] = acc.get(c, torch.zeros(D, dtype=self.dtype, device=self.device)) - J1[i]
        for i, c in enumerate(W2):
            acc[c] = acc.get(c, torch.zeros(D, dtype=self.dtype, device=self.device)) + J2[i]
        tot = sum(float((v ** 2).sum()) for v in acc.values())
        return float(self.release.sigma * np.sqrt(tot))
