"""
eval_focaldice.py
Quick test-set evaluation of the DBAT+Focal+Dice ablation checkpoint
(dbat_focaldice_best.pt). Reports aggregate precision/recall/F1/IoU/Dice
on the 590-image test set, computed the same way as evaluate_dbat.py
(pooled TP/FP/FN across the whole test set).

Run:  python eval_focaldice.py --config config.yaml
"""
import argparse, yaml
import numpy as np
import torch
from pathlib import Path
from dataset import get_dataloaders
from dbat import build_dbat

@torch.no_grad()
def evaluate(model, loader, device, thr=0.5):
    model.eval()
    TP=FP=FN=0.0
    for batch in loader:
        images, labels = batch[0], batch[1]
        images = images.to(device); labels = labels.to(device)
        logits = model(images)
        preds = (torch.sigmoid(logits) > thr).float()
        y = (labels > 0.5).float()
        TP += (preds * y).sum().item()
        FP += (preds * (1 - y)).sum().item()
        FN += ((1 - preds) * y).sum().item()
    eps=1e-6
    prec = TP/(TP+FP+eps); rec = TP/(TP+FN+eps)
    f1 = 2*prec*rec/(prec+rec+eps)
    iou = TP/(TP+FP+FN+eps); dice = 2*TP/(2*TP+FP+FN+eps)
    return prec, rec, f1, iou, dice

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thr = cfg["evaluation"]["threshold"]
    loaders = get_dataloaders(cfg, model_type="swin")   # DBAT uses 3-ch

    model = build_dbat(cfg).to(device)
    ckpt = Path(cfg["paths"]["checkpoints"]) / "dbat_focaldice_best.pt"
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model_state"])
    print(f"Loaded {ckpt.name}  (epoch {state.get('epoch','?')}, "
          f"val IoU {state.get('best_val_iou', float('nan')):.4f})")

    prec, rec, f1, iou, dice = evaluate(model, loaders["test"], device, thr)
    print("\nDBAT + Focal+Dice (connectivity OFF) — TEST SET")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  IoU:       {iou:.4f}")
    print(f"  Dice:      {dice:.4f}")
    print("\nFor Table 4.2 comparison:")
    print(f"  Config 2  DBAT+BCE+Dice    IoU 0.4341")
    print(f"  Config 4  DBAT+Focal+Dice  IoU {iou:.4f}   <-- this run")
    print(f"  Config 3  DBAT+BWFD        IoU 0.4478")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml")
    main(ap.parse_args())
