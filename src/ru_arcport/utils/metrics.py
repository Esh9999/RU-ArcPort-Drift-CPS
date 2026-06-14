from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

def auroc(y_true: np.ndarray, score_id_like: np.ndarray) -> float:
    return float(roc_auc_score(y_true, score_id_like))

def fpr_at_95_tpr(y_true: np.ndarray, score_id_like: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, score_id_like)
    idx = np.where(tpr >= 0.95)[0]
    if len(idx) == 0:
        return float(fpr[-1])
    return float(fpr[idx[0]])

def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)
