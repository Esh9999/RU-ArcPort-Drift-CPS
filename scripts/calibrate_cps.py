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
from ru_arcport.conformal.cps import fit_cps
from ru_arcport.ood.mahalanobis import fit_mahalanobis
from ru_arcport.utils.io import save_json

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
    model.to(device)
    model.eval()

    tf = build_transforms(int(cfg["model"]["image_size"]), train=False)
    ds_map = load_domain_datasets(cfg["data"]["root"], cfg["data"]["id_dir"], cfg["data"]["domains"], tf)
    if len(ds_map) == 0:
        raise FileNotFoundError("Нет калибровочных данных в data/id/...")

    alpha = float(cfg["cps"]["alpha"])
    score_mode = str(cfg["cps"]["score"])

    cps_out = {"alpha": alpha, "score_mode": score_mode, "domains": {}}
    maha_out = {"domains": {}}

    for dom, ds in ds_map.items():
        dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=int(cfg["train"]["num_workers"]))
        probs_list, y_list, emb_list = [], [], []
        for x, y, _ in tqdm(dl, desc=f"calib {dom}"):
            x = x.to(device)
            logits, probs, emb = model(x)
            probs_list.append(probs.detach().cpu().numpy())
            y_list.append(y.numpy())
            emb_list.append(emb.detach().cpu().numpy())

        probs = np.concatenate(probs_list, 0)
        y = np.concatenate(y_list, 0)
        emb = np.concatenate(emb_list, 0)

        calib = fit_cps(probs, y, alpha=alpha, score_mode=score_mode)
        cps_out["domains"][dom] = {"qhat": float(calib.qhat)}

        maha = fit_mahalanobis(emb, y)
        dom_dir = Path(out_dir) / "mahalanobis" / dom
        dom_dir.mkdir(parents=True, exist_ok=True)
        labels_sorted = np.array(sorted(list(maha.class_means.keys())), dtype=np.int64)
        means = np.stack([maha.class_means[int(k)] for k in labels_sorted], axis=0)
        np.save(dom_dir / "precision.npy", maha.precision)
        np.save(dom_dir / "labels.npy", labels_sorted)
        np.save(dom_dir / "means.npy", means)
        maha_out["domains"][dom] = {"path": str(dom_dir)}

    save_json(Path(out_dir) / "cps_calib.json", cps_out)
    save_json(Path(out_dir) / "mahalanobis_index.json", maha_out)
    print("Saved CPS + Mahalanobis artifacts to:", out_dir)

if __name__ == "__main__":
    main()
