"""Federated training in PyTorch: FedAvg, FedProx, SCAFFOLD, FedAdam, optional DP-SGD.

Recipe (reported in the paper, App. C): every participating client runs K local SGD
steps with minibatch size B per round (K fixed for every algorithm, so SCAFFOLD's
control-variate update uses the true step count, CODE_REVIEW E7), all algorithms share
the same client optimiser and learning rate (CODE_REVIEW E1), and evaluation always
uses the fixed held-out split of every state (CODE_REVIEW B2).

All participating clients step together: their parameters form one [C, P] tensor and
their minibatches one [C, B, d] tensor.

DP-SGD (record-level, inside every client): Poisson subsampling with rate q = B / n_i
(implemented exactly as a Binomial(n_i, q) batch size followed by a uniform subset),
per-sample clipping to norm `dp_clip`, Gaussian noise of std dp_noise * dp_clip on the
sum, division by the expected batch size B. Accounting: fedsel.dp.compose_with_dpsgd.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..data import TaskData, model_dim, model_inputs
from .metrics import evaluate
from .models import FlatMLP
from .selectors import make_selector


@dataclass
class FLConfig:
    arch: str = "mlp"
    algorithm: str = "fedavg"        # fedavg | fedprox | scaffold | fedadam
    rounds: int = 100
    local_steps: int = 50
    batch: int = 128
    lr: float = 0.1                  # client SGD learning rate (all algorithms)
    mu: float = 0.01                 # FedProx proximal weight
    server_lr: float = 1.0           # global step; for FedAdam the server Adam lr
    adam_b1: float = 0.9
    adam_b2: float = 0.99
    adam_tau: float = 1e-3
    selector: str = "full"           # per-round participation inside the federation
    per_round: Optional[int] = None  # clients per round (None = all)
    dp_noise: Optional[float] = None # DP-SGD noise multiplier (None = no DP-SGD)
    dp_clip: float = 1.0
    eval_every: int = 10
    device: str = "cpu"
    weighting: str = "size"          # size | uniform aggregation weights


def _loss(net: FlatMLP, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-sample loss: BCE for one logit, cross-entropy otherwise (y holds class ids)."""
    if net.d_out == 1:
        return F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return F.cross_entropy(logits.reshape(-1, net.d_out), y.reshape(-1).long(),
                           reduction="none").reshape(y.shape)


def _per_sample_grads(net: FlatMLP, theta: torch.Tensor, X: torch.Tensor, y: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
    """theta [C,P], X [C,B,d], y/mask [C,B] -> per-sample grads [C,B,P] (0 where masked)."""
    from torch.func import grad, vmap

    def loss_one(th, xb, yb):
        return _loss(net, net.forward(th, xb[None])[0][None], yb[None])[0]

    per_client = vmap(grad(loss_one), in_dims=(None, 0, 0))          # over samples
    g = vmap(per_client, in_dims=(0, 0, 0))(theta, X, y)              # over clients
    return g * mask.unsqueeze(-1)


def run_fl(td: TaskData, federation: Sequence[str], cfg: FLConfig, seed: int,
           eval_states: Optional[Sequence[str]] = None) -> Dict:
    t0 = time.time()
    dev = cfg.device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    sch = td.schema

    Xs = [torch.as_tensor(model_inputs(sch, td.train[s]), dtype=torch.float32) for s in federation]
    ys = [torch.as_tensor(td.train[s].y, dtype=torch.float32) for s in federation]
    n = torch.tensor([len(y) for y in ys], device=dev)
    off = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(n.cpu(), 0)[:-1]]).to(dev)
    Xall, yall = torch.cat(Xs).to(dev), torch.cat(ys).to(dev)
    sizes = n.cpu().numpy().astype(float)

    eval_states = list(eval_states or td.test.keys())
    Xte = torch.cat([torch.as_tensor(model_inputs(sch, td.test[s]), dtype=torch.float32)
                     for s in eval_states]).to(dev)
    yte = np.concatenate([td.test[s].y for s in eval_states])
    st_te = np.concatenate([np.full(len(td.test[s].y), i) for i, s in enumerate(eval_states)])
    groups = {a: np.concatenate([td.test[s].codes[:, sch.features.index(a)] for s in eval_states])
              for a in sch.sensitive}

    n_cls = sch.n_classes
    net = FlatMLP(cfg.arch, model_dim(sch), 1 if n_cls == 2 else n_cls)
    x = net.init(gen, dev)
    P, Ncl = net.P, len(federation)
    c_glob = torch.zeros(P, device=dev, dtype=torch.float32)
    c_loc = torch.zeros(Ncl, P, device=dev, dtype=torch.float32)
    m_ad = torch.zeros_like(c_glob); v_ad = torch.zeros_like(c_glob)
    sel = make_selector(cfg.selector, Ncl, cfg.per_round or Ncl, rng, sizes)
    history: List[Dict] = []
    participation = np.zeros(Ncl, dtype=int)

    def predict(vec):
        act = torch.sigmoid if net.d_out == 1 else (lambda z: torch.softmax(z, -1))
        with torch.no_grad():
            return torch.cat([act(net.forward(vec, Xte[i:i + 262144]))
                              for i in range(0, len(Xte), 262144)]).cpu().numpy()

    for r in range(cfg.rounds):
        chosen = sorted(int(c) for c in sel.select())
        participation[chosen] += 1
        ch = torch.tensor(chosen, device=dev)
        C = len(chosen)
        theta = x.expand(C, P).clone()
        loss_acc = torch.zeros(C, device=dev, dtype=torch.float32)
        for _ in range(cfg.local_steps):
            if cfg.dp_noise is None:
                u = torch.rand(C, cfg.batch, generator=gen, device=dev, dtype=torch.float32)
                idx = off[ch, None] + (u * n[ch, None]).long()
                mask = None
            else:
                q = (cfg.batch / n[ch].to(torch.float32)).clamp(max=1.0)
                bsz = torch.binomial(n[ch].to(torch.float32), q, generator=gen).long()
                bmax = max(int(bsz.max()), 1)
                idx = torch.stack([torch.randperm(int(n[c]), generator=gen, device=dev)[:bmax]
                                   for c in chosen]) + off[ch, None]
                mask = (torch.arange(bmax, device=dev)[None] < bsz[:, None]).to(torch.float32)
            Xb, yb = Xall[idx], yall[idx]
            if mask is None:
                th = theta.detach().requires_grad_(True)
                losses = _loss(net, net.forward(th, Xb), yb).mean(1)
                (g,) = torch.autograd.grad(losses.sum(), th)
                loss_acc += losses.detach()
            else:
                ps = _per_sample_grads(net, theta.detach(), Xb, yb, mask)
                norms = ps.norm(dim=-1, keepdim=True)
                ps = ps * (cfg.dp_clip / (norms + 1e-12)).clamp(max=1.0)
                noise = torch.randn(C, P, generator=gen, device=dev, dtype=torch.float32) * cfg.dp_noise * cfg.dp_clip
                g = (ps.sum(1) + noise) / cfg.batch
                with torch.no_grad():
                    l = _loss(net, net.forward(theta, Xb), yb)
                    loss_acc += (l * mask).sum(1) / mask.sum(1).clamp(min=1)
            if cfg.algorithm == "fedprox":
                g = g + cfg.mu * (theta - x)
            elif cfg.algorithm == "scaffold":
                g = g - c_loc[ch] + c_glob
            theta = theta.detach() - cfg.lr * g
        delta = theta - x                                                    # [C, P]
        w = n[ch].to(torch.float32) if cfg.weighting == "size" else torch.ones(C, device=dev)
        w = w / w.sum()
        dx = (w[:, None] * delta).sum(0)
        if cfg.algorithm == "scaffold":
            c_new = c_loc[ch] - c_glob + (x - theta) / (cfg.local_steps * cfg.lr)
            c_glob = c_glob + (c_new - c_loc[ch]).sum(0) / Ncl
            c_loc[ch] = c_new
        if cfg.algorithm == "fedadam":
            m_ad = cfg.adam_b1 * m_ad + (1 - cfg.adam_b1) * dx
            v_ad = cfg.adam_b2 * v_ad + (1 - cfg.adam_b2) * dx * dx
            x = x + cfg.server_lr * m_ad / (v_ad.sqrt() + cfg.adam_tau)
        else:
            x = x + cfg.server_lr * dx
        losses_d = {c: float(v) / cfg.local_steps for c, v in zip(chosen, loss_acc.cpu())}
        sel.update(chosen, losses_d)
        if (r + 1) % cfg.eval_every == 0 or r + 1 == cfg.rounds:
            met = evaluate(predict(x), yte, groups)
            met.update(round=r + 1, train_loss=float(np.mean(list(losses_d.values()))))
            history.append(met)

    prob = predict(x)
    final = evaluate(prob, yte, groups)
    pred = (prob >= 0.5).astype(int) if prob.ndim == 1 else prob.argmax(1)
    per_state = {s: float((pred[st_te == i] == yte[st_te == i]).mean()) for i, s in enumerate(eval_states)}
    return {"final": final, "history": history, "per_state_acc": per_state,
            "participation": participation.tolist(), "federation": list(federation),
            "config": asdict(cfg), "seed": seed, "seconds": time.time() - t0}
