from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from typing import Deque
import numpy as np
from scipy.stats import ks_2samp

@dataclass
class DriftState:
    window: Deque[float]
    window_size: int

def init_state(window_size: int) -> DriftState:
    return DriftState(window=deque(maxlen=window_size), window_size=window_size)

def update_window(state: DriftState, value: float) -> None:
    state.window.append(float(value))

def detect_drift_ks(reference: np.ndarray, current: np.ndarray, p_value: float = 0.01) -> bool:
    if len(reference) < 20 or len(current) < 20:
        return False
    return bool(ks_2samp(reference, current).pvalue < p_value)

def update_threshold_by_unknown_rate(scores: np.ndarray, target_unknown_rate: float) -> float:
    target_unknown_rate = float(np.clip(target_unknown_rate, 0.001, 0.5))
    return float(np.quantile(scores, 1.0 - target_unknown_rate))
