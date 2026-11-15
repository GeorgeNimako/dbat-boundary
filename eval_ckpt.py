"""
eval_ckpt.py
Evaluate any DBAT checkpoint on the test set.
Usage:  python eval_ckpt.py --config config.yaml --ckpt dbat_focaldice_conn01_best.pt
"""
import argparse, yaml
import torch
from pathlib import Path
from dataset import get_dataloaders
from dbat import build_dbat

@torch.no_grad()
def evaluate(model, loader, device, thr=0.5):
    model.eval(); TP=FP=FN=0.0
    for batch in loader:
        images, labels = batch[0], batch[1]
        images=images.to(device); labels=labels.to(device)
        preds=(torch.sigmoid(model(images))>thr).float()
        y=(labels>0.5).float()
        TP+=(preds*y).sum().item(); FP+=(preds*(1-y)).sum().item(); FN+=((1-preds)*y).sum().item()
    e=1e-6
    prec=TP/(TP+FP+e); rec=TP/(TP+FN+e); f1=2*prec*rec/(prec+rec+e)
    iou=TP/(TP+FP+FN+e); dice=2*TP/(2*TP+FP+FN+e)
    return prec,rec,f1,iou,dice

def main(a):
    cfg=yaml.safe_load(open(a.config))
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thr=cfg["evaluation"]["threshold"]
    loaders=get_dataloaders(cfg,model_type="swin")
    model=build_dbat(cfg).to(dev)
    ck=Path(cfg["paths"]["checkpoints"])/a.ckpt
    st=torch.load(ck,map_location=dev); model.load_state_dict(st["model_state"])
    print(f"Loaded {a.ckpt}  (epoch {st.get('epoch','?')}, val IoU {st.get('best_val_iou',float('nan')):.4f})")
    p,r,f,i,d=evaluate(model,loaders["test"],dev,thr)
    print(f"\nTEST SET:\n  Precision {p:.4f}\n  Recall    {r:.4f}\n  F1        {f:.4f}\n  IoU       {i:.4f}\n  Dice      {d:.4f}")
    print(f"\nContext:")
    print(f"  DBAT+BCE+Dice         IoU 0.4341")
    print(f"  DBAT+Focal+Dice       IoU 0.4663  (connectivity OFF)")
    print(f"  DBAT+BWFD (lam=0.3)    IoU 0.4478")
    print(f"  THIS RUN              IoU {i:.4f}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="config.yaml")
    ap.add_argument("--ckpt",required=True)
    main(ap.parse_args())
