from __future__ import annotations
import torch

def msp(logits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    return probs.max(dim=1).values

def entropy(logits: torch.Tensor, probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = torch.clamp(probs, eps, 1.0)
    ent = -(p * torch.log(p)).sum(dim=1)
    return -ent  # higher = more ID-like

def energy(logits: torch.Tensor, probs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    e = -temperature * torch.logsumexp(logits / temperature, dim=1)
    return -e  # higher = more ID-like

SCORERS = {"msp": msp, "entropy": entropy, "energy": energy}
