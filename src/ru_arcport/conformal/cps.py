from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class CPSDomainCalib:
    alpha: float
    qhat: float
    score_mode: str

def _nonconf(prob_true: float, score_mode: str) -> float:
    if score_mode == "1_minus_prob":
        return 1.0 - float(prob_true)
    if score_mode == "nll":
        eps = 1e-12
        return -float(np.log(max(prob_true, eps)))
    raise ValueError(score_mode)

def fit_cps(probs: np.ndarray, labels: np.ndarray, alpha: float, score_mode: str) -> CPSDomainCalib:
    n = probs.shape[0]
    scores = np.array([_nonconf(probs[i, int(labels[i])], score_mode) for i in range(n)], dtype=np.float32)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    qhat = float(np.partition(scores, k - 1)[k - 1])
    return CPSDomainCalib(alpha=alpha, qhat=qhat, score_mode=score_mode)

def predict_set(probs_one: np.ndarray, calib: CPSDomainCalib) -> List[int]:
    K = probs_one.shape[0]
    out: List[int] = []
    for y in range(K):
        if _nonconf(float(probs_one[y]), calib.score_mode) <= calib.qhat:
            out.append(int(y))
    return out
