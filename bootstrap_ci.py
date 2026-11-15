"""
bootstrap_ci.py
Paired bootstrap 95% CIs for the median per-image IoU difference
(DBAT+BWFD minus each comparator), over the same n=205 identity-paired
tumour-present test images used in the Wilcoxon analysis.

Run:  python bootstrap_ci.py --config config.yaml
"""
import argparse, yaml
import numpy as np
import torch
from dataset import get_dataloaders
from wilcoxon_test_corrected import (get_per_image_iou_dl, get_classical_iou_dict,
                                     load_baseline_model, load_dbat_model)

def boot_ci_median_diff(a, b, n_boot=10000, seed=42):
    """Paired bootstrap CI for median(a-b). a,b aligned by identity."""
    rng = np.random.default_rng(seed)
    d = a - b
    n = len(d)
    med = np.median(d)
    idx = rng.integers(0, n, size=(n_boot, n))      # resample pairs
    boot_meds = np.median(d[idx], axis=1)
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    return med, lo, hi

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thr = cfg["evaluation"]["threshold"]; MINP = 10
    L_swin = get_dataloaders(cfg, model_type="swin", return_stem=True)
    L_unet = get_dataloaders(cfg, model_type="unet", return_stem=True)

    iou = {}
    for name in ["canny"]:
        iou[name] = get_classical_iou_dict(cfg, name, thr, MINP)
    for key, L in [("unet", L_unet), ("swin", L_swin), ("hybrid", L_swin)]:
        m = load_baseline_model(cfg, key, device)
        if m: iou[key] = get_per_image_iou_dl(m, L["test"], device, thr, MINP); del m; torch.cuda.empty_cache()
    for lt in ["bwfd", "combined"]:
        m = load_dbat_model(cfg, lt, device)
        if m: iou[f"dbat_{lt}"] = get_per_image_iou_dl(m, L_swin["test"], device, thr, MINP); del m; torch.cuda.empty_cache()

    comps = [("Canny","canny"),("U-Net","unet"),("Swin-Tiny","swin"),
             ("Hybrid","hybrid"),("DBAT+BCE+Dice","dbat_combined")]
    A = iou["dbat_bwfd"]
    print(f"\n{'Comparison':<18}{'n':>5}{'medΔIoU':>10}{'95% CI':>22}")
    print("-"*55)
    for label, kb in comps:
        if kb not in iou: print(f"{label:<18} (missing)"); continue
        shared = sorted(set(A) & set(iou[kb]))
        a = np.array([A[s] for s in shared]); b = np.array([iou[kb][s] for s in shared])
        med, lo, hi = boot_ci_median_diff(a, b)
        print(f"{label:<18}{len(shared):>5}{med:>+10.4f}   [{lo:+.4f}, {hi:+.4f}]")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml")
    main(ap.parse_args())
