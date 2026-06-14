from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ResNetEmbeddingClassifier(nn.Module):
    def __init__(self, backbone: str = "resnet18", num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        if backbone != "resnet18":
            raise ValueError("Only resnet18 is supported in this scaffold.")
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor):
        emb = self.backbone(x)
        logits = self.classifier(emb)
        probs = F.softmax(logits, dim=1)
        return logits, probs, emb
