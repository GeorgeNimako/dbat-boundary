"""
wilcoxon_conn01.py
Full statistical analysis for the NEW headline model: DBAT + Focal+Dice+Connectivity(lambda3=0.1),
checkpoint dbat_focaldice_conn01_best.pt (test IoU 0.4736).

Computes, against each comparator, on the identity-paired tumour-present test images:
  - median per-image IoU difference
  - Wilcoxon signed-rank Z, p (full precision)
  - effect size r = |Z|/sqrt(n_eff)
  - Holm-Bonferroni and Bonferroni adjusted p
  - paired bootstrap 95% CI for the median difference (10,000 resamples, seed 42)

Comparators include the key new one: vs DBAT+Focal+Dice (connectivity OFF),
which isolates whether connectivity@0.1 gives a statistically real gain.

Run:  python wilcoxon_conn01.py --config config.yaml
"""
import argparse, csv, yaml
import numpy as np
import torch
from pathlib import Path
from scipy.stats import wilcoxon
from dataset import get_dataloaders
from dbat import build_dbat
from wilcoxon_test_corrected import (get_per_image_iou_dl, get_classical_iou_dict,
                                     load_baseline_model, holm_bonferroni, bonferroni)

def load_dbat_named(cfg, ckpt_name, device):
    model = build_dbat(cfg).to(device)
    ck = Path(cfg["paths"]["checkpoints"]) / ckpt_name
    model.load_state_dict(torch.load(ck, map_location=device)["model_state"])
    model.eval()
    return model

def paired_wilcoxon(iou_a, iou_b):
    shared = sorted(set(iou_a) & set(iou_b))
    a = np.array([iou_a[s] for s in shared]); b = np.array([iou_b[s] for s in shared])
    diff = a - b; nz = diff[diff != 0]; n = len(nz)
    if n == 0:
        return dict(n=len(shared), z=0, p=1.0, r=0, med=0, lo=0, hi=0)
    W, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", correction=True)
    mean_T = n*(n+1)/4.0; var_T = n*(n+1)*(2*n+1)/24.0
    z = (W - mean_T)/np.sqrt(var_T) if var_T > 0 else 0.0
    r = abs(z)/np.sqrt(n)
    # paired bootstrap CI on median diff
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    bmeds = np.median(diff[idx], axis=1)
    lo, hi = np.percentile(bmeds, [2.5, 97.5])
    return dict(n=len(shared), z=float(z), p=float(p), r=float(r),
                med=float(np.median(diff)), lo=float(lo), hi=float(hi))

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thr = cfg["evaluation"]["threshold"]; MINP = 10
    L_swin = get_dataloaders(cfg, model_type="swin", return_stem=True)
    L_unet = get_dataloaders(cfg, model_type="unet", return_stem=True)

    iou = {}
    print("  canny..."); iou["canny"] = get_classical_iou_dict(cfg, "canny", thr, MINP)
    for key, L in [("unet", L_unet), ("swin", L_swin), ("hybrid", L_swin)]:
        print(f"  {key}...")
        m = load_baseline_model(cfg, key, device)
        if m: iou[key] = get_per_image_iou_dl(m, L["test"], device, thr, MINP); del m; torch.cuda.empty_cache()
    # the no-connectivity DBAT (focaldice, boundary=0.0)
    print("  dbat_focaldice (conn OFF)...")
    iou["focaldice"] = get_per_image_iou_dl(load_dbat_named(cfg,"dbat_focaldice_best.pt",device),
                                            L_swin["test"], device, thr, MINP); torch.cuda.empty_cache()
    # the original lambda=0.3 model
    print("  dbat_bwfd (lambda=0.3)...")
    iou["bwfd03"] = get_per_image_iou_dl(load_dbat_named(cfg,"dbat_bwfd_best.pt",device),
                                         L_swin["test"], device, thr, MINP); torch.cuda.empty_cache()
    # NEW headline: lambda=0.1
    print("  dbat_conn01 (lambda=0.1, NEW headline)...")
    iou["conn01"] = get_per_image_iou_dl(load_dbat_named(cfg,"dbat_focaldice_conn01_best.pt",device),
                                         L_swin["test"], device, thr, MINP); torch.cuda.empty_cache()

    comps = [("Canny","canny"),("U-Net","unet"),("Swin-Tiny","swin"),("Hybrid","hybrid"),
             ("Focal+Dice (conn OFF)","focaldice"),("BWFD lam=0.3","bwfd03")]
    A = iou["conn01"]
    rows, pvals = [], []
    for label, kb in comps:
        if kb not in iou: continue
        r = paired_wilcoxon(A, iou[kb]); rows.append((label, r)); pvals.append(r["p"])
    pvals = np.array(pvals)
    ph, _ = holm_bonferroni(pvals); pb = bonferroni(pvals)

    def fp(p): return "<0.001" if p < 0.001 else f"{p:.4f}"
    print(f"\nHEADLINE: DBAT + Focal+Dice+Connectivity(lambda3=0.1)  [test IoU 0.4736]")
    print(f"{'vs':<24}{'n':>5}{'Z':>9}{'medDIoU':>10}{'95% CI':>22}{'r':>7}{'pHolm':>9}{'pBonf':>9}")
    print("-"*95)
    out=[]
    for (label, r), h, b in zip(rows, ph, pb):
        print(f"{label:<24}{r['n']:>5}{r['z']:>9.2f}{r['med']:>+10.4f}"
              f"   [{r['lo']:+.4f}, {r['hi']:+.4f}]{r['r']:>7.3f}{fp(h):>9}{fp(b):>9}")
        out.append(dict(comparison=label, n=r['n'], z=round(r['z'],3),
                        median_diff=round(r['med'],4), ci_lo=round(r['lo'],4), ci_hi=round(r['hi'],4),
                        r=round(r['r'],3), p_holm=float(h), p_bonf=float(b)))
    csvp = Path(cfg["paths"]["results"])/"wilcoxon_conn01.csv"
    with open(csvp,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print(f"\nSaved -> {csvp}")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml")
    main(ap.parse_args())
