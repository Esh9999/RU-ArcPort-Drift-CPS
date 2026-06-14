from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, List

Decision = Literal["ALARM","OBSERVE","UNKNOWN","NO_EVENT"]

@dataclass
class PolicyConfig:
    alarm_threat_threshold: float = 0.80
    observe_threat_threshold: float = 0.55
    mahalanobis_high: float = 12.0
    mahalanobis_medium: float = 8.0

def uncertainty_label(cps_set: List[int], maha: float, cfg: PolicyConfig) -> str:
    if len(cps_set) == 0 or maha >= cfg.mahalanobis_high:
        return "HIGH"
    if len(cps_set) > 1 or maha >= cfg.mahalanobis_medium:
        return "MEDIUM"
    return "LOW"

def decide(threat_score: float, cps_set: List[int], maha: float, cfg: PolicyConfig) -> Decision:
    u = uncertainty_label(cps_set, maha, cfg)
    if u == "HIGH":
        return "UNKNOWN"
    if threat_score >= cfg.alarm_threat_threshold and u == "LOW":
        return "ALARM"
    if threat_score >= cfg.observe_threat_threshold or u == "MEDIUM":
        return "OBSERVE"
    return "NO_EVENT"
