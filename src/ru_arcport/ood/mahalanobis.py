from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
from sklearn.covariance import LedoitWolf

@dataclass
class MahalanobisModel:
    class_means: Dict[int, np.ndarray]
    precision: np.ndarray

def fit_mahalanobis(embeddings: np.ndarray, labels: np.ndarray) -> MahalanobisModel:
    class_means: Dict[int, np.ndarray] = {}
    for c in np.unique(labels):
        class_means[int(c)] = embeddings[labels == c].mean(axis=0)
    cov = LedoitWolf().fit(embeddings).covariance_
    precision = np.linalg.inv(cov)
    return MahalanobisModel(class_means=class_means, precision=precision)

def mahalanobis_score(model: MahalanobisModel, emb: np.ndarray) -> float:
    best = None
    for mu in model.class_means.values():
        diff = emb - mu
        dist = float(diff.T @ model.precision @ diff)
        best = dist if best is None else min(best, dist)
    return float(best if best is not None else 1e9)
