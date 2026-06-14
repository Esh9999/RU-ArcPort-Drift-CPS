from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from ru_arcport.config import load_config, ensure_dir
from ru_arcport.utils.seed import set_seed
from ru_arcport.data.datasets import build_transforms, load_domain_datasets
from ru_arcport.models.backbone import ResNetEmbeddingClassifier

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    device = torch.device(cfg["project"]["device"])
    out_dir = ensure_dir(cfg["project"]["output_dir"])

    tf = build_transforms(int(cfg["model"]["image_size"]), train=True)
    ds_map = load_domain_datasets(cfg["data"]["root"], cfg["data"]["id_dir"], cfg["data"]["domains"], tf)
    if len(ds_map) == 0:
        raise FileNotFoundError("Не нашёл данные: data/id/<domain>/<class>/...")
    ds = ConcatDataset(list(ds_map.values()))
    dl = DataLoader(ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=True, num_workers=int(cfg["train"]["num_workers"]))

    model = ResNetEmbeddingClassifier(cfg["model"]["backbone"], int(cfg["model"]["num_classes"]), bool(cfg["model"]["pretrained"])).to(device)
    opt = optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(int(cfg["train"]["epochs"])):
        pbar = tqdm(dl, desc=f"epoch {ep+1}")
        for x, y, _ in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits, probs, emb = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))

    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, Path(out_dir) / "model.pt")
    print("Saved:", Path(out_dir) / "model.pt")

if __name__ == "__main__":
    main()
