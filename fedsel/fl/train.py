"""Federated training in PyTorch: FedAvg, FedProx, SCAFFOLD, FedAdam, optional DP-SGD.

Recipe (reported in the paper, App. C): every participating client runs K local SGD
steps with minibatch size B per round (K fixed for every algorithm, so SCAFFOLD's
control-variate update uses the true step count, CODE_REVIEW E7), all algorithms share
the same client optimiser and learning rate (CODE_REVIEW E1), and evaluation always
uses the fixed held-out split of every state (CODE_REVIEW B2).

All participating clients step together: their parameters form one [C, P] tensor and
their minibatches one [C, B, d] tensor.

FairFed (Ezzeldin et al., AAAI 2023): the aggregation weight of client i starts at n_i / n and
moves by -beta (D_i - mean_j D_j) every round, where D_i = |EOD_global - EOD_i| compares the
equal-opportunity difference of the global model on the client's data with that on the union of
the participating clients (computed from aggregated group counts), then is clipped at 0 and
normalized.
FedFB (Zeng et al., 2021), equal-opportunity version: FairBatch in FL. The server keeps one weight
lambda_s per sensitive group for the positive records, every client weights the loss of its positive
records of group s by lambda_s, and the server moves lambda_s by alpha (L_s - mean L) / mean L from
the aggregated group losses of the positive records, then renormalizes to mean 1.

DP-SGD (record-level, inside every client): Poisson subsampling with rate q = B / n_i
(implemented exactly as a Binomial(n_i, q) batch size followed by a uniform subset),
per-sample clipping to norm `dp_clip`, Gaussian noise of std dp_noise * dp_clip on the
sum, division by the expected batch size B. Accounting: fedsel.dp.compose_with_dpsgd.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Union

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
    dp_noise: Optional[Union[float, Sequence[float]]] = None  # DP-SGD noise multiplier, one per client
                                                               # of the federation or shared (None = no DP-SGD)
    dp_clip: float = 1.0
    eval_every: int = 10
    device: str = "cpu"
    weighting: str = "size"          # size | uniform aggregation weights
    fair: Optional[str] = None       # None | fairfed | fedfb | fade (binary tasks, no DP-SGD)
    fair_attr: Optional[str] = None  # sensitive attribute (default: first of the schema)
    fair_beta: float = 1.0           # FairFed weight-update step
    fair_alpha: float = 0.05         # FedFB group-weight step
    fair_lam: float = 0.1            # FADE-OptW regulariser (Bendoukha et al. 2025)
    class_weight: Optional[str] = None  # None | balanced: loss weight n/(K n_c) from the federation's label counts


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


def _fade_weights(f: np.ndarray, w0: np.ndarray, lam: float) -> np.ndarray:
    """FADE-OptW (Bendoukha et al. 2025), cancellation form: min_w (sum_i w_i f_i)^2 + lam ||w - w0||^2 on the simplex."""
    from scipy.optimize import minimize
    m = len(f)
    res = minimize(lambda w: float(w @ f) ** 2 + lam * float(((w - w0) ** 2).sum()), w0,
                   jac=lambda w: 2 * float(w @ f) * f + 2 * lam * (w - w0), method="SLSQP", bounds=[(0, 1)] * m,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(m)}])
    w = np.clip(res.x, 0, None)
    return w / w.sum() if w.sum() > 0 else w0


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
    cw_rec = None                                     # per-record class weight (None = unweighted loss)
    if cfg.class_weight == "balanced":
        cls = yall.long()
        cnt = torch.bincount(cls, minlength=sch.n_classes).to(torch.float32)
        cw = torch.where(cnt > 0, len(yall) / (int((cnt > 0).sum()) * cnt.clamp(min=1)), torch.zeros_like(cnt))
        cw_rec = cw[cls]                              # mean 1 over the federation's records
    elif cfg.class_weight is not None:
        raise ValueError(f"unknown class_weight {cfg.class_weight}")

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
    if cfg.dp_noise is not None:
        sig = torch.as_tensor(np.broadcast_to(np.asarray(cfg.dp_noise, dtype=np.float32), (Ncl,)).copy(), device=dev)
    if cfg.fair is not None:
        if cfg.dp_noise is not None or n_cls != 2:
            raise ValueError("fair aggregation is implemented for binary tasks without DP-SGD")
        fa = cfg.fair_attr or sch.sensitive[0]
        s_codes = np.concatenate([td.train[s].codes[:, sch.features.index(fa)] for s in federation])
        g_vals = np.unique(s_codes)
        sall = torch.as_tensor(np.searchsorted(g_vals, s_codes), device=dev)       # group index per record
        G = len(g_vals)
        lam = torch.ones(G, device=dev)                  # FedFB group weights (positive records)
        omega = (n.to(torch.float32) / n.sum()).clone()  # FairFed aggregation weights
        cl_of = torch.repeat_interleave(torch.arange(Ncl, device=dev), n)

        def group_stats(vec):
            """Per client and group: (#positives, #true positives, loss sum on positives)."""
            with torch.no_grad():
                logit = torch.cat([net.forward(vec[None], Xall[i:i + 262144][None])[0]
                                   for i in range(0, len(yall), 262144)])
                loss = F.binary_cross_entropy_with_logits(logit, yall, reduction="none")
                pos = yall > 0.5
                key = cl_of * G + sall
                P_ = torch.zeros(Ncl * G, device=dev).index_add_(0, key[pos], torch.ones(int(pos.sum()), device=dev))
                TP = torch.zeros(Ncl * G, device=dev).index_add_(0, key[pos], (logit[pos] > 0).float())
                L_ = torch.zeros(Ncl * G, device=dev).index_add_(0, key[pos], loss[pos])
            return P_.view(Ncl, G), TP.view(Ncl, G), L_.view(Ncl, G)

        def eod(P_, TP):
            """Signed TPR difference for two groups (as in FairFed), max-min gap otherwise."""
            tpr = TP / P_.clamp(min=1)
            ok = P_ > 0
            if G == 2:
                return torch.where(ok.all(-1), tpr[:, 1] - tpr[:, 0], torch.zeros_like(tpr[:, 0]))
            return (torch.where(ok, tpr, -torch.inf).max(-1).values
                    - torch.where(ok, tpr, torch.inf).min(-1).values).nan_to_num(0.0)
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
                losses = _loss(net, net.forward(th, Xb), yb)
                if cfg.fair == "fedfb":
                    losses = losses * torch.where(yb > 0.5, lam[sall[idx]], torch.ones_like(yb))
                if cw_rec is not None:
                    losses = losses * cw_rec[idx]
                losses = losses.mean(1)
                (g,) = torch.autograd.grad(losses.sum(), th)
                loss_acc += losses.detach()
            else:
                ps = _per_sample_grads(net, theta.detach(), Xb, yb, mask)
                norms = ps.norm(dim=-1, keepdim=True)
                ps = ps * (cfg.dp_clip / (norms + 1e-12)).clamp(max=1.0)
                if cw_rec is not None:                # weight after clipping, scaled by the largest weight so
                    ps = ps * (cw_rec[idx] / cw_rec.max())[..., None]   # each record still moves the sum by <= C
                noise = torch.randn(C, P, generator=gen, device=dev, dtype=torch.float32) * sig[ch, None] * cfg.dp_clip
                g = (ps.sum(1) + noise) / cfg.batch
                with torch.no_grad():
                    l = _loss(net, net.forward(theta, Xb), yb)
                    if cw_rec is not None:
                        l = l * cw_rec[idx]
                    loss_acc += (l * mask).sum(1) / mask.sum(1).clamp(min=1)
            if cfg.algorithm == "fedprox":
                g = g + cfg.mu * (theta - x)
            elif cfg.algorithm == "scaffold":
                g = g - c_loc[ch] + c_glob
            theta = theta.detach() - cfg.lr * g
        delta = theta - x                                                    # [C, P]
        w = n[ch].to(torch.float32) if cfg.weighting == "size" else torch.ones(C, device=dev)
        if cfg.fair == "fairfed":
            P_, TP, _ = group_stats(x)
            d_loc = (eod(P_[ch], TP[ch]) - eod(P_[ch].sum(0, keepdim=True), TP[ch].sum(0, keepdim=True))).abs()
            om = omega[ch] - cfg.fair_beta * (d_loc - d_loc.mean())
            omega[ch] = om.clamp(min=0)
            w = omega[ch] if float(omega[ch].sum()) > 0 else w
        if cfg.fair == "fade":
            # FADE-OptW: every client reports the signed EOD of its updated model on its own records, and the
            # server picks the aggregation weights min_w (sum_i w_i f_i)^2 + lam ||w - w0||^2 on the simplex
            f = np.zeros(C)
            with torch.no_grad():
                for j, c in enumerate(chosen):
                    sl = slice(int(off[c]), int(off[c]) + int(n[c]))
                    lg = net.forward(theta[j][None], Xall[sl][None])[0]
                    pos = yall[sl] > 0.5
                    key = sall[sl][pos]
                    P_ = torch.zeros(G, device=dev).index_add_(0, key, torch.ones(int(pos.sum()), device=dev))
                    TP = torch.zeros(G, device=dev).index_add_(0, key, (lg[pos] > 0).float())
                    f[j] = float(eod(P_[None], TP[None])[0])
            w = torch.as_tensor(_fade_weights(f, (w / w.sum()).cpu().numpy().astype(np.float64), cfg.fair_lam),
                                device=dev, dtype=torch.float32)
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
        if cfg.fair == "fedfb":
            P_, _, L_ = group_stats(x)
            Lg = L_[ch].sum(0) / P_[ch].sum(0).clamp(min=1)
            has = P_[ch].sum(0) > 0
            Lm = Lg[has].mean()
            lam = torch.where(has, (lam + cfg.fair_alpha * (Lg - Lm) / Lm.clamp(min=1e-8)).clamp(min=0.05), lam)
            lam = lam / lam[has].mean()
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

    def _bal(m):
        """Balanced accuracy on the records selected by m (mean recall over the classes present)."""
        return float(np.mean([(pred[m & (yte == c)] == c).mean() for c in np.unique(yte[m])]))

    per_state_bal = {s: _bal(st_te == i) for i, s in enumerate(eval_states)}
    fair_state = {}
    if cfg.fair is not None:
        fair_state = {"groups": [int(v) for v in g_vals], "lambda": lam.tolist(), "omega": omega.tolist()}
    return {"final": final, "history": history, "per_state_acc": per_state, "per_state_bal_acc": per_state_bal,
            "fair_state": fair_state,
            "participation": participation.tolist(), "federation": list(federation),
            "config": asdict(cfg), "seed": seed, "seconds": time.time() - t0}
