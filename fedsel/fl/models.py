"""Batched functional MLPs: the parameters of C clients are one tensor [C, P], so all
participating clients take their local steps together in one batched matmul."""
from __future__ import annotations

import math
from typing import List

import torch

ARCHS = {
    "logreg": [],
    "mlp": [64, 32],          # default architecture of the paper
    "mlp_wide": [256, 128],
    "mlp_img": [256],         # head on frozen image embeddings / pixels
}


class FlatMLP:
    def __init__(self, arch: str, d_in: int, d_out: int = 1):
        self.d_out = d_out
        self.dims: List[int] = [d_in] + ARCHS[arch] + [d_out]
        self.shapes = []
        for a, b in zip(self.dims[:-1], self.dims[1:]):
            self.shapes += [(a, b), (b,)]
        self.sizes = [math.prod(s) for s in self.shapes]
        self.P = sum(self.sizes)

    def init(self, gen: torch.Generator, device: str) -> torch.Tensor:
        """PyTorch nn.Linear default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
        out, last_fan = [], None
        for shp in self.shapes:
            fan = shp[0] if len(shp) == 2 else last_fan
            last_fan = fan
            bound = 1.0 / math.sqrt(fan)
            out.append((torch.rand(math.prod(shp), generator=gen, device=device, dtype=torch.float32) * 2 - 1) * bound)
        return torch.cat(out)

    def forward(self, theta: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """theta [C, P], X [C, B, d] -> logits [C, B] (d_out = 1) or [C, B, d_out].
        theta [P] and X [B, d] also work."""
        single = theta.dim() == 1
        if single:
            theta, X = theta[None], X[None]
        C = theta.shape[0]
        h, o = X, 0
        L = len(self.dims) - 1
        for l in range(L):
            a, b = self.dims[l], self.dims[l + 1]
            W = theta[:, o:o + a * b].reshape(C, a, b); o += a * b
            bias = theta[:, o:o + b]; o += b
            h = torch.baddbmm(bias.unsqueeze(1), h, W)
            if l < L - 1:
                h = torch.relu(h)
        out = h.squeeze(-1) if self.d_out == 1 else h
        return out[0] if single else out
