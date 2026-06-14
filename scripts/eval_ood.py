from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ru_arcport.config import load_config, ensure_dir
from ru_arcport.data.datasets import build_transforms, load_domain_datasets
from ru_arcport.models.backbone import ResNetEmbeddingClassifier
from ru_arcport.ood.scorers import SCORERS
from ru_arcport.utils.metrics import auroc, fpr_at_95_tpr, expected_calibration_error

def collect(model, dl, device):
    logits_list, probs_list, y_list = [], [], []
    for x, y, _ in tqdm(dl, leave=False):
        x = x.to(device)
        with torch.no_grad():
            logits, probs, emb = model(x)
        logits_list.append(logits.cpu().numpy())
        probs_list.append(probs.cpu().numpy())
        y_list.append(y.numpy())
    return np.concatenate(logits_list,0), np.concatenate(probs_list,0), np.concatenate(y_list,0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = ensure_dir(cfg["project"]["output_dir"])
    device = torch.device(cfg["project"]["device"])

    ckpt = torch.load(Path(out_dir) / "model.pt", map_location="cpu")
    model = ResNetEmbeddingClassifier(cfg["model"]["backbone"], int(cfg["model"]["num_classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device); model.eval()

    tf = build_transforms(int(cfg["model"]["image_size"]), train=False)
    id_map = load_domain_datasets(cfg["data"]["root"], cfg["data"]["id_dir"], cfg["data"]["domains"], tf)
    ood_map = load_domain_datasets(cfg["data"]["root"], cfg["data"]["ood_dir"], cfg["data"]["domains"], tf)

    report = {}
    scorers = [s for s in cfg["ood"]["scorers"] if s in SCORERS]
    if not scorers: scorers = ["msp"]

    for dom in sorted(set(id_map.keys()) & set(ood_map.keys())):
        id_dl = DataLoader(id_map[dom], batch_size=32, shuffle=False, num_workers=int(cfg["train"]["num_workers"]))
        ood_dl = DataLoader(ood_map[dom], batch_size=32, shuffle=False, num_workers=int(cfg["train"]["num_workers"]))

        id_logits, id_probs, id_y = collect(model, id_dl, device)
        ood_logits, ood_probs, _ = collect(model, ood_dl, device)

        y_true = np.concatenate([np.ones(len(id_probs)), np.zeros(len(ood_probs))], axis=0)
        ece = expected_calibration_error(id_probs, id_y)

        dom_res = {"ece_id": float(ece), "scorers": {}}
        for s in scorers:
            fn = SCORERS[s]
            id_score = fn(torch.from_numpy(id_logits), torch.from_numpy(id_probs)).numpy()
            ood_score = fn(torch.from_numpy(ood_logits), torch.from_numpy(ood_probs)).numpy()
            score = np.concatenate([id_score, ood_score], axis=0)
            dom_res["scorers"][s] = {"auroc": auroc(y_true, score), "fpr@95tpr": fpr_at_95_tpr(y_true, score)}
        report[dom] = dom_res

    out_path = Path(out_dir) / "ood_report.json"
    import json
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
