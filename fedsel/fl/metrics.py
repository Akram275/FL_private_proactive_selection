"""Utility and group-fairness metrics on a pooled test set.

Fairness gaps are max-min over groups with at least `min_group` test records, and are
always absolute values (CODE_REVIEW E8).

A gap alone is minimised by a constant classifier (every group gets the same prediction,
so SPD = EOD = EOdds = 0). Every gap is therefore reported with a group-wise utility that
a constant classifier cannot game: the worst-group balanced accuracy
min_g (TPR_g + TNR_g) / 2, which is exactly 0.5 for a constant predictor, and the
overall positive-prediction rate, which exposes degenerate predictors."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score


def _rate(mask: np.ndarray, pred: np.ndarray) -> float:
    return float(pred[mask].mean()) if mask.any() else np.nan


def evaluate(prob: np.ndarray, y: np.ndarray, groups: Dict[str, np.ndarray],
             min_group: int = 100) -> Dict[str, float]:
    y = y.astype(np.int64)
    if prob.ndim == 2:   # multi-class: accuracy, balanced accuracy, worst-class recall
        pred = prob.argmax(1)
        rec = [float((pred[y == c] == c).mean()) for c in np.unique(y)]
        out = {"acc": float((pred == y).mean()), "bal_acc": float(np.mean(rec)),
               "worst_class_recall": float(np.min(rec))}
        for name, g in groups.items():
            accs = [float((pred[g == v] == y[g == v]).mean()) for v in np.unique(g)
                    if (g == v).sum() >= min_group]
            out[f"acc_gap_{name}"] = float(max(accs) - min(accs)) if accs else np.nan
            out[f"worst_acc_{name}"] = float(min(accs)) if accs else np.nan
        return out
    pred = (prob >= 0.5).astype(np.int64)
    tpr = _rate(y == 1, pred)
    tnr = 1 - _rate(y == 0, pred)
    out = {"acc": float((pred == y).mean()), "bal_acc": 0.5 * (tpr + tnr),
           "auc": float(roc_auc_score(y, prob)) if 0 < y.mean() < 1 else np.nan,
           "pos_rate": float(pred.mean())}
    for name, g in groups.items():
        pos, tprs, fprs, accs, bals = [], [], [], [], []
        for v in np.unique(g):
            m = g == v
            if m.sum() < min_group:
                continue
            pos.append(_rate(m, pred))
            tprs.append(_rate(m & (y == 1), pred))
            fprs.append(_rate(m & (y == 0), pred))
            accs.append(float((pred[m] == y[m]).mean()))
            if not (np.isnan(tprs[-1]) or np.isnan(fprs[-1])):
                bals.append(0.5 * (tprs[-1] + 1 - fprs[-1]))
        tprs = [t for t in tprs if not np.isnan(t)]
        fprs = [f for f in fprs if not np.isnan(f)]
        out[f"spd_{name}"] = float(max(pos) - min(pos)) if pos else np.nan
        out[f"eod_{name}"] = float(max(tprs) - min(tprs)) if tprs else np.nan
        out[f"eodds_{name}"] = (float(max(max(tprs) - min(tprs), max(fprs) - min(fprs)))
                                if tprs and fprs else np.nan)
        out[f"worst_acc_{name}"] = float(min(accs)) if accs else np.nan
        out[f"worst_bal_acc_{name}"] = float(min(bals)) if bals else np.nan
        out[f"worst_tpr_{name}"] = float(min(tprs)) if tprs else np.nan
    return out
