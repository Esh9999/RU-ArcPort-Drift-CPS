from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from ru_arcport.config import load_config, ensure_dir
from ru_arcport.data.datasets import build_transforms, load_domain_datasets
from ru_arcport.models.backbone import ResNetEmbeddingClassifier
from ru_arcport.ood.scorers import SCORERS
from ru_arcport.drift.drift import init_state, update_window, detect_drift_ks, update_threshold_by_unknown_rate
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
    model.to(device); model.eval()

    tf = build_transforms(int(cfg["model"]["image_size"]), train=False)
    id_map = load_domain_datasets(cfg["data"]["root"], cfg["data"]["id_dir"], cfg["data"]["domains"], tf)
    ood_map = load_domain_datasets(cfg["data"]["root"], cfg["data"]["ood_dir"], cfg["data"]["domains"], tf)

    scorer_name = "entropy" if "entropy" in cfg["ood"]["scorers"] else "msp"
    scorer = SCORERS[scorer_name]

    W = int(cfg["drift"]["window_size"])
    update_every = int(cfg["drift"]["update_every"])
    target_unknown = float(cfg["drift"]["target_unknown_rate"])
    state = init_state(W)
    threshold = None
    reference = None

    events = []
    step = 0

    for dom in cfg["data"]["domains"]:
        if dom not in id_map or dom not in ood_map:
            continue
        id_dl = DataLoader(id_map[dom], batch_size=16, shuffle=True, num_workers=0)
        ood_dl = DataLoader(ood_map[dom], batch_size=16, shuffle=True, num_workers=0)
        id_it, ood_it = iter(id_dl), iter(ood_dl)

        for _ in range(80):
            step += 1
            use_id = np.random.rand() < 0.7
            try:
                x, y, _ = next(id_it if use_id else ood_it)
            except StopIteration:
                break
            x = x.to(device)
            with torch.no_grad():
                logits, probs, emb = model(x)
            id_like = scorer(logits.cpu(), probs.cpu()).numpy()
            for sc in id_like:
                ood_like = -float(sc)  # higher => more OOD-like
                update_window(state, ood_like)
                if threshold is None and len(state.window) >= W:
                    arr = np.array(state.window, dtype=np.float32)
                    threshold = update_threshold_by_unknown_rate(arr, target_unknown)
                    reference = arr.copy()
                if threshold is not None:
                    unknown = bool(ood_like >= threshold)
                    events.append({"step": step, "domain": dom, "ood_like": ood_like, "unknown": unknown})

                if threshold is not None and (step % update_every == 0) and len(state.window) >= W:
                    cur = np.array(state.window, dtype=np.float32)
                    if detect_drift_ks(reference, cur, p_value=0.01):
                        threshold = update_threshold_by_unknown_rate(cur, target_unknown)
                        reference = cur.copy()

    save_json(Path(out_dir) / "stream_sim.json", {"scorer": scorer_name, "threshold": threshold, "events": events})
    print("Saved:", Path(out_dir) / "stream_sim.json")

if __name__ == "__main__":
    main()
