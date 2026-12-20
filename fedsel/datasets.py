"""Dataset registry: every loader returns a TaskData whose clients carry public codes
(for the release) and model inputs.

  acs:<Task>        Folktables task, clients = 50 states (fedsel.data.load_task)
  cifar10           CIFAR-10, one pooled client (use a partition regime). Released
                    variables: quantized PCA coordinates of frozen ResNet-18 (ImageNet)
                    embeddings + the class. Model: MLP head on the embeddings.
  femnist           FEMNIST (LEAF/TFF), clients = writers, 62 classes; model on pixels.
  femnist10         FEMNIST digits only (10 classes).

For image data, the PCA axes and the bin edges of the released variables are fitted on
*public auxiliary data* that never belongs to a client: half of the CIFAR-10 test set
(the other half is the evaluation set), and 10% of the FEMNIST writers.
"""
from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional

import numpy as np

from .data import DEFAULT_ROOT, ClientData, TaskData, load_task
from .domains import TaskSchema, label_spec, quantile_spec

FEMNIST_DIR = os.environ.get("FEDSEL_FEMNIST", os.path.expanduser("~/datasets/fed_emnist"))


def _pca_codes(public: np.ndarray, n_comp: int, bins: int):
    """Fit PCA + quantile bins on public data, return (transform, specs)."""
    mu = public.mean(0)
    U, S, Vt = np.linalg.svd(public - mu, full_matrices=False)
    W = Vt[:n_comp].T
    Z = (public - mu) @ W
    specs = {f"Z{j + 1}": quantile_spec(f"Z{j + 1}", Z[:, j], bins) for j in range(n_comp)}
    return (lambda X: (X - mu) @ W), specs


def _image_task(name: str, emb_tr, y_tr, emb_te, y_te, public, n_classes, n_comp, bins,
                clients: Optional[Dict[str, np.ndarray]] = None, x_tr=None, x_te=None,
                test_clients: Optional[Dict[str, np.ndarray]] = None) -> TaskData:
    proj, specs = _pca_codes(public, n_comp, bins)
    feats = list(specs)
    specs["label"] = label_spec(n_classes)
    x_tr = emb_tr if x_tr is None else x_tr
    x_te = emb_te if x_te is None else x_te
    sch = TaskSchema(name, feats, sensitive=[], custom_specs=specs, input_dim=x_tr.shape[1])

    def make(Xemb, X, y):
        Z = proj(Xemb)
        codes = np.stack([specs[f].encode(Z[:, j]) for j, f in enumerate(feats)]
                         + [y.astype(np.int64)], axis=1)
        return ClientData(Z, y.astype(np.int64), codes, X.astype(np.float32))

    tr_all = make(emb_tr, x_tr, y_tr)
    te_all = make(emb_te, x_te, y_te)
    if clients is None:
        train = {"pool": tr_all}
    else:
        from .data import subset
        train = {c: subset(tr_all, idx) for c, idx in clients.items()}
    if test_clients is None:
        test = {"pooled": te_all}
    else:
        from .data import subset
        test = {c: subset(te_all, idx) for c, idx in test_clients.items()}
    return TaskData(sch, train, test)


# ---------------------------------------------------------------------------
# CIFAR-10
# ---------------------------------------------------------------------------

def _cifar_raw(root: str):
    d = os.path.join(root, "cifar10", "cifar-10-batches-py")
    def load(f):
        with open(os.path.join(d, f), "rb") as fh:
            z = pickle.load(fh, encoding="bytes")
        return z[b"data"].reshape(-1, 3, 32, 32), np.array(z[b"labels"])
    tr = [load(f"data_batch_{i}") for i in range(1, 6)]
    te = load("test_batch")
    return np.concatenate([t[0] for t in tr]), np.concatenate([t[1] for t in tr]), te[0], te[1]


def _resnet18_embed(images: np.ndarray, device: str = "cuda", batch: int = 256) -> np.ndarray:
    import torch
    import torchvision
    from torch.nn import functional as F
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.as_tensor(images[i:i + batch], device=device).float() / 255.0
            x = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
            out.append(m((x - mean) / std).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def load_cifar10(root: str = DEFAULT_ROOT, n_comp: int = 6, bins: int = 4, device: str = "cuda",
                 split_seed: int = 0) -> TaskData:
    cache = os.path.join(root, "cache", "cifar10_resnet18.npz")
    if not os.path.exists(cache):
        Xtr, ytr, Xte, yte = _cifar_raw(root)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, etr=_resnet18_embed(Xtr, device), ytr=ytr, ete=_resnet18_embed(Xte, device), yte=yte)
    z = np.load(cache)
    etr, ytr, ete, yte = z["etr"], z["ytr"], z["ete"], z["yte"]
    perm = np.random.default_rng(split_seed).permutation(len(yte))
    pub, ev = perm[:len(perm) // 2], perm[len(perm) // 2:]
    mu, sd = ete[pub].mean(0), ete[pub].std(0) + 1e-6           # public standardization
    x_tr, x_te = (etr - mu) / sd, (ete[ev] - mu) / sd
    return _image_task("cifar10", etr, ytr, ete[ev], yte[ev], ete[pub], 10, n_comp, bins,
                       x_tr=x_tr, x_te=x_te)


# ---------------------------------------------------------------------------
# FEMNIST (TFF h5 layout: examples/<writer>/{pixels, label})
# ---------------------------------------------------------------------------

def load_femnist(digits_only: bool = False, n_comp: int = 6, bins: int = 4, public_frac: float = 0.1,
                 max_writers: Optional[int] = None, seed: int = 0) -> TaskData:
    import h5py
    rng = np.random.default_rng(seed)
    with h5py.File(os.path.join(FEMNIST_DIR, "fed_emnist_train.h5"), "r") as ftr, \
            h5py.File(os.path.join(FEMNIST_DIR, "fed_emnist_test.h5"), "r") as fte:
        writers = sorted(ftr["examples"].keys())
        writers = list(rng.permutation(writers))
        n_pub = int(public_frac * len(writers))
        pub_w, cl_w = writers[:n_pub], writers[n_pub:]
        if max_writers:
            cl_w = cl_w[:max_writers]

        def grab(f, ws):
            X, y, own = [], [], []
            for w in ws:
                g = f["examples"][w]
                lab = g["label"][()]
                pix = g["pixels"][()].reshape(len(lab), -1)
                if digits_only:
                    keep = lab < 10
                    lab, pix = lab[keep], pix[keep]
                X.append(pix.astype(np.float32)); y.append(lab.astype(np.int64)); own += [w] * len(lab)
            return np.concatenate(X), np.concatenate(y), np.array(own)
        Xp, _, _ = grab(ftr, pub_w)
        Xtr, ytr, otr = grab(ftr, cl_w)
        Xte, yte, ote = grab(fte, cl_w)
    clients = {w: np.flatnonzero(otr == w) for w in cl_w}
    clients = {w: idx for w, idx in clients.items() if len(idx) >= 10}
    test_clients = {w: np.flatnonzero(ote == w) for w in clients}
    nc = 10 if digits_only else 62
    td = _image_task("femnist10" if digits_only else "femnist", Xtr, ytr, Xte, yte, Xp, nc,
                     n_comp, bins, clients=clients, test_clients=test_clients)
    # evaluate on the union of the writers' test sets
    from .data import concat
    td.test = {"pooled": concat(list(td.test.values()))}
    return td


# ---------------------------------------------------------------------------

def load_dataset(name: str) -> Dict:
    """Returns {"task": TaskData, "fl": default FLConfig overrides}."""
    if name.startswith("acs:"):
        return {"task": load_task(name.split(":", 1)[1]), "fl": {}}
    if name == "cifar10":
        return {"task": load_cifar10(), "fl": {"arch": "mlp_img", "lr": 0.05}}
    if name in ("femnist", "femnist10"):
        return {"task": load_femnist(digits_only=name == "femnist10"),
                "fl": {"arch": "mlp_img", "lr": 0.05, "batch": 32, "local_steps": 20}}
    raise ValueError(name)
