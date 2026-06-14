from __future__ import annotations
from pathlib import Path
from typing import List
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image

from ru_arcport.config import load_config
from ru_arcport.models.backbone import ResNetEmbeddingClassifier
from ru_arcport.data.datasets import build_transforms
from ru_arcport.conformal.cps import CPSDomainCalib, predict_set
from ru_arcport.policy.decision import PolicyConfig, decide, uncertainty_label
from ru_arcport.utils.io import load_json
from ru_arcport.ood.mahalanobis import MahalanobisModel, mahalanobis_score

class InferRequest(BaseModel):
    image_path: str
    domain: str = "day"

class InferResponse(BaseModel):
    decision: str
    domain: str
    probs: List[float]
    threat_score: float
    cps_set: List[int]
    mahalanobis: float
    uncertainty: str

app = FastAPI(title="RU-ArcPort Drift-CPS API")

cfg = load_config("configs/default.yaml")
device = torch.device(cfg["project"]["device"])
out_dir = Path(cfg["project"]["output_dir"])

ckpt = torch.load(out_dir / "model.pt", map_location="cpu")
model = ResNetEmbeddingClassifier(cfg["model"]["backbone"], int(cfg["model"]["num_classes"]), pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.to(device); model.eval()

tf = build_transforms(int(cfg["model"]["image_size"]), train=False)
cps_json = load_json(out_dir / "cps_calib.json")
maha_index = load_json(out_dir / "mahalanobis_index.json")
policy_cfg = PolicyConfig(**cfg["policy"])

def load_maha(domain: str) -> MahalanobisModel:
    if domain not in maha_index["domains"]:
        domain = next(iter(maha_index["domains"].keys()))
    p = Path(maha_index["domains"][domain]["path"])
    precision = np.load(p / "precision.npy")
    labels = np.load(p / "labels.npy")
    means = np.load(p / "means.npy")
    class_means = {int(labels[i]): means[i] for i in range(len(labels))}
    return MahalanobisModel(class_means=class_means, precision=precision)

def get_calib(domain: str) -> CPSDomainCalib:
    alpha = float(cps_json["alpha"])
    score_mode = str(cps_json["score_mode"])
    if domain not in cps_json["domains"]:
        domain = next(iter(cps_json["domains"].keys()))
    qhat = float(cps_json["domains"][domain]["qhat"])
    return CPSDomainCalib(alpha=alpha, qhat=qhat, score_mode=score_mode)

@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest):
    img_path = Path(req.image_path)
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {img_path}")
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, probs, emb = model(x)

    probs_np = probs.squeeze(0).cpu().numpy()
    threat_score = float(probs_np[1]) if len(probs_np) > 1 else float(probs_np.max())
    cps_set = predict_set(probs_np, get_calib(req.domain))
    maha = load_maha(req.domain)
    mscore = float(mahalanobis_score(maha, emb.squeeze(0).cpu().numpy()))
    unc = uncertainty_label(cps_set, mscore, policy_cfg)
    dec = decide(threat_score, cps_set, mscore, policy_cfg)

    return InferResponse(
        decision=dec,
        domain=req.domain,
        probs=[float(x) for x in probs_np.tolist()],
        threat_score=threat_score,
        cps_set=cps_set,
        mahalanobis=mscore,
        uncertainty=unc,
    )
