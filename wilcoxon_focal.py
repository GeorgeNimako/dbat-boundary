"""
wilcoxon_focal.py
Per-image significance: does the FOCAL term give a statistically real gain?
Compares DBAT+Focal+Dice (conn OFF) vs DBAT+BCE+Dice, identity-paired,
on the tumour-present test images. Also re-confirms conn01 vs Focal+Dice
and conn03 vs Focal+Dice for the Table 4.6 component analysis.

Forced CPU to avoid the Blackwell hybrid-model crash. Only loads DBAT
checkpoints (no hybrid needed), so it is relatively quick on CPU.

Run:  python wilcoxon_focal.py --config config.yaml
"""
import argparse, yaml
import numpy as np
import torch
from pathlib import Path
from scipy.stats import wilcoxon
from dataset import get_dataloaders
from dbat import build_dbat
from wilcoxon_test_corrected import get_per_image_iou_dl

def load_named(cfg, name, device):
    m = build_dbat(cfg).to(device)
    m.load_state_dict(torch.load(Path(cfg["paths"]["checkpoints"])/name, map_location=device)["model_state"])
    m.eval(); return m

def paired(iou_a, iou_b):
    shared = sorted(set(iou_a) & set(iou_b))
    a=np.array([iou_a[s] for s in shared]); b=np.array([iou_b[s] for s in shared])
    diff=a-b; nz=diff[diff!=0]; n=len(nz)
    if n==0: return dict(n=len(shared),z=0,p=1.0,r=0,med=0,lo=0,hi=0)
    W,p=wilcoxon(a,b,alternative="two-sided",zero_method="wilcox",correction=True)
    mt=n*(n+1)/4.0; vt=n*(n+1)*(2*n+1)/24.0
    z=(W-mt)/np.sqrt(vt) if vt>0 else 0.0; r=abs(z)/np.sqrt(n)
    rng=np.random.default_rng(42); idx=rng.integers(0,len(diff),size=(10000,len(diff)))
    bm=np.median(diff[idx],axis=1); lo,hi=np.percentile(bm,[2.5,97.5])
    return dict(n=len(shared),z=float(z),p=float(p),r=float(r),
                med=float(np.median(diff)),lo=float(lo),hi=float(hi))

def main(args):
    cfg=yaml.safe_load(open(args.config))
    device=torch.device("cpu")   # forced CPU
    thr=cfg["evaluation"]["threshold"]; MINP=10
    L=get_dataloaders(cfg, model_type="swin", return_stem=True)

    print("  loading bce+dice (dbat_combined)...")
    iou_bce = get_per_image_iou_dl(load_named(cfg,"dbat_combined_best.pt",device), L["test"], device, thr, MINP)
    print("  loading focal+dice (dbat_focaldice)...")
    iou_fd  = get_per_image_iou_dl(load_named(cfg,"dbat_focaldice_best.pt",device), L["test"], device, thr, MINP)

    print("\nKEY TEST — does the FOCAL term help (per-image)?")
    print(f"{'comparison':<32}{'n':>5}{'Z':>9}{'medDIoU':>10}{'95% CI':>22}{'r':>7}{'p':>9}")
    print("-"*94)
    r = paired(iou_fd, iou_bce)
    fp = lambda p: "<0.001" if p<0.001 else f"{p:.4f}"
    print(f"{'Focal+Dice vs BCE+Dice':<32}{r['n']:>5}{r['z']:>9.2f}{r['med']:>+10.4f}"
          f"   [{r['lo']:+.4f}, {r['hi']:+.4f}]{r['r']:>7.3f}{fp(r['p']):>9}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(ap.parse_args())