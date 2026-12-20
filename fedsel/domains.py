"""Public discretization of ACS variables.

Every variable is mapped to integer codes 0..d-1 over a *fixed, public* domain
that does not depend on any client's data. For variables that can be missing,
code 0 is the "missing / not in universe" bin (folktables encodes NaN as -1). With fixed
domains, every client releases tables of identical shape, which is what the
sensitivity analysis of the Gaussian mechanism assumes (CODE_REVIEW D1).

Two kinds of variables:
- categorical: an explicit list of ACS PUMS codes (2018 data dictionary).
- binned: numerical values cut at fixed public edges (np.digitize, left-closed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class VarSpec:
    name: str
    codes: Optional[Sequence[float]] = None   # categorical codes (excluding NA)
    edges: Optional[Sequence[float]] = None   # binned: interior edges, left-closed
    lower: float = 0.0                         # binned: values < lower are NA
    numeric: bool = False                      # also feed a scaled numeric value to the model
    scale: float = 1.0                         # public scaling constant for the model input
    has_na: bool = True                        # public fact: can the variable be missing?
    groups: Optional[Sequence[Sequence[float]]] = None  # categorical: codes merged into one bin

    @property
    def size(self) -> int:
        if self.groups is not None:
            base = len(self.groups)
        else:
            base = len(self.codes) if self.codes is not None else len(self.edges) + 1
        return base + int(self.has_na)

    def encode(self, x: np.ndarray, strict: bool = False) -> np.ndarray:
        """Map raw values to codes. Out-of-domain values go to the NA bin (code 0)
        when has_na, otherwise to code 0 as well, and `strict` raises instead."""
        x = np.asarray(x, dtype=float)
        off = int(self.has_na)
        if self.groups is not None:
            out = np.zeros(x.shape, dtype=np.int64)
            ok = np.zeros(x.shape, dtype=bool)
            for g, members in enumerate(self.groups):
                hit = np.isin(x, np.asarray(members, dtype=float))
                out[hit] = g + off
                ok |= hit
        elif self.codes is not None:
            codes = np.asarray(self.codes, dtype=float)
            pos = np.searchsorted(codes, x)
            pos_c = np.clip(pos, 0, len(codes) - 1)
            ok = codes[pos_c] == x
            out = np.where(ok, pos_c + off, 0)
        else:
            ok = np.isfinite(x) & (x >= self.lower)
            out = np.where(ok, np.digitize(np.where(ok, x, self.lower),
                                           np.asarray(self.edges, dtype=float)) + off, 0)
        if strict and not self.has_na and not ok.all():
            raise ValueError(f"{self.name}: {int((~ok).sum())} values outside the public domain")
        return out.astype(np.int64)


def _rng(a: int, b: int) -> List[float]:
    return [float(v) for v in range(a, b + 1)]


# ACS PUMS 2018 codes. Missing / not-in-universe is folktables' -1, mapped to bin 0.
# "fine" domains: close to the raw codes (kept for the ablation of Sec. 7).
VARS_FINE: Dict[str, VarSpec] = {
    # binned
    "AGEP": VarSpec("AGEP", edges=[18, 30, 45, 65], numeric=True, scale=100.0, has_na=False),
    "SCHL": VarSpec("SCHL", edges=[16, 17, 21, 22, 23], lower=1),
    "WKHP": VarSpec("WKHP", edges=[10, 20, 30, 39, 41, 50], lower=1, numeric=True, scale=100.0),
    "OCCP": VarSpec("OCCP", edges=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000], lower=1),
    "POBP": VarSpec("POBP", edges=[60, 100, 200, 300, 310, 400, 500], lower=1, has_na=False),
    "PINCP": VarSpec("PINCP", edges=[1, 15000, 30000, 50000, 75000, 100000, 200000],
                     lower=-1e9, numeric=True, scale=1e5),
    "POVPIP": VarSpec("POVPIP", edges=[50, 100, 150, 200, 300, 400, 501], lower=0,
                      numeric=True, scale=501.0),
    "JWMNP": VarSpec("JWMNP", edges=[10, 20, 30, 45, 60, 90], lower=1, numeric=True, scale=200.0),
    # categorical
    "COW": VarSpec("COW", codes=_rng(1, 9)),
    "MAR": VarSpec("MAR", codes=_rng(1, 5), has_na=False),
    "RELP": VarSpec("RELP", codes=_rng(0, 17), has_na=False),
    "SEX": VarSpec("SEX", codes=[1.0, 2.0], has_na=False),
    "RAC1P": VarSpec("RAC1P", codes=_rng(1, 9), has_na=False),
    "DIS": VarSpec("DIS", codes=[1.0, 2.0], has_na=False),
    "ESP": VarSpec("ESP", codes=_rng(1, 8)),
    "CIT": VarSpec("CIT", codes=_rng(1, 5), has_na=False),
    "MIG": VarSpec("MIG", codes=_rng(1, 3)),
    "MIL": VarSpec("MIL", codes=_rng(1, 4)),
    "ANC": VarSpec("ANC", codes=[1.0, 2.0, 3.0, 4.0, 8.0], has_na=False),
    "NATIVITY": VarSpec("NATIVITY", codes=[1.0, 2.0], has_na=False),
    "DEAR": VarSpec("DEAR", codes=[1.0, 2.0], has_na=False),
    "DEYE": VarSpec("DEYE", codes=[1.0, 2.0], has_na=False),
    "DREM": VarSpec("DREM", codes=[1.0, 2.0]),  # NA for age < 5
    "ESR": VarSpec("ESR", codes=_rng(1, 6)),
    "FER": VarSpec("FER", codes=[1.0, 2.0]),
    "GCL": VarSpec("GCL", codes=[1.0, 2.0]),
    "JWTR": VarSpec("JWTR", codes=_rng(1, 12)),
    # binary label (0/1) of every task; the NA bin stays empty
    "label": VarSpec("label", codes=[0.0, 1.0], has_na=False),
}

# "coarse" domains (default): official major groups of the ACS codebook. Large tables
# are dominated by noise-filled cells at realistic budgets (bias of the plug-in MI grows
# with the number of cells below the noise level), so the release uses coarse public
# groupings. See notes in the paper, Sec. 4.1 and the domain ablation.
_COARSE: Dict[str, VarSpec] = {
    # reference person / partner (spouse, unmarried partner) / child / other relative /
    # non-relative / group quarters
    "RELP": VarSpec("RELP", groups=[[0], [1, 13], [2, 3, 4], [5, 6, 7, 8, 9, 10],
                                    [11, 12, 14, 15], [16, 17]], has_na=False),
    # private / government / self-employed / unpaid family work or unemployed
    "COW": VarSpec("COW", groups=[[1, 2], [3, 4, 5], [6, 7], [8, 9]]),
    # White / Black / Asian / other (incl. AIAN, NHPI, other, two or more)
    "RAC1P": VarSpec("RAC1P", groups=[[1], [2], [6], [3, 4, 5, 7, 8, 9]], has_na=False),
    # five SOC major occupation groups (2018 OCCP codes)
    "OCCP": VarSpec("OCCP", edges=[3600, 4700, 6000, 7700], lower=1),
    # US incl. territories / Europe / Asia / Americas, Africa, Oceania
    "POBP": VarSpec("POBP", edges=[100, 200, 300], lower=1, has_na=False),
    # < HS / HS or GED / some college or associate / bachelor / graduate
    "SCHL": VarSpec("SCHL", edges=[16, 18, 21, 22], lower=1),
    "WKHP": VarSpec("WKHP", edges=[20, 35, 41, 50], lower=1, numeric=True, scale=100.0),
    # car, taxi, motorcycle / public transit / bicycle, walk / home / other
    "JWTR": VarSpec("JWTR", groups=[[1, 7, 8], [2, 3, 4, 5, 6], [9, 10], [11], [12]]),
    # employed / unemployed / armed forces / not in labor force
    "ESR": VarSpec("ESR", groups=[[1, 2], [3], [4, 5], [6]]),
    # both parents in LF / both parents, not both in LF / father only / mother only
    "ESP": VarSpec("ESP", groups=[[1], [2, 3, 4], [5, 6], [7, 8]]),
    "POVPIP": VarSpec("POVPIP", edges=[100, 200, 400], lower=0, numeric=True, scale=501.0),
    "PINCP": VarSpec("PINCP", edges=[1, 15000, 30000, 60000], lower=-1e9, numeric=True, scale=1e5),
}
VARS_COARSE: Dict[str, VarSpec] = {**VARS_FINE, **_COARSE}
DOMAINS = {"fine": VARS_FINE, "coarse": VARS_COARSE}
VARS = VARS_COARSE   # default

# Geography codes identify the client itself and carry no transferable signal.
EXCLUDED_FROM_RELEASE = {"ST", "PUMA", "POWPUMA"}


@dataclass
class TaskSchema:
    """Variables released for one task. `sensitive` drive the fairness terms of the
    objective; every other released feature is a candidate predictive feature."""
    task: str
    features: List[str]
    sensitive: List[str] = field(default_factory=lambda: ["SEX", "RAC1P"])
    target: str = "label"
    domain: str = "coarse"
    custom_specs: Optional[Dict[str, VarSpec]] = None   # non-ACS datasets
    input_dim: Optional[int] = None                     # set when clients carry model inputs

    @property
    def specs(self) -> Dict[str, VarSpec]:
        return self.custom_specs if self.custom_specs is not None else DOMAINS[self.domain]

    @property
    def n_classes(self) -> int:
        return self.specs[self.target].size

    @property
    def variables(self) -> List[str]:
        return list(self.features) + [self.target]

    @property
    def non_sensitive(self) -> List[str]:
        return [f for f in self.features if f not in self.sensitive]

    def sizes(self) -> List[int]:
        return [self.specs[v].size for v in self.variables]

    def encode(self, df) -> np.ndarray:
        """DataFrame with raw ACS columns + 'label' -> int codes [n, V]."""
        return np.stack([self.specs[v].encode(df[v].to_numpy()) for v in self.variables], axis=1)


def label_spec(n_classes: int) -> VarSpec:
    return VarSpec("label", codes=[float(c) for c in range(n_classes)], has_na=False)


def quantile_spec(name: str, public_values: np.ndarray, bins: int) -> VarSpec:
    """Binned variable whose edges are quantiles of *public* auxiliary data."""
    qs = np.quantile(public_values, np.linspace(0, 1, bins + 1)[1:-1])
    return VarSpec(name, edges=[float(q) for q in qs], lower=-np.inf, has_na=False)


def task_schema(task: str, sensitive: Optional[List[str]] = None,
                domain: str = "coarse") -> TaskSchema:
    import folktables
    feats = [f for f in getattr(folktables, task).features if f not in EXCLUDED_FROM_RELEASE]
    missing = [f for f in feats if f not in VARS]
    if missing:
        raise KeyError(f"no public domain for {missing}")
    return TaskSchema(task, feats, sensitive=sensitive or ["SEX", "RAC1P"], domain=domain)
