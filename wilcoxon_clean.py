"""
wilcoxon_clean.py — clean patient-level split significance tests.
Reuses the audited functions from wilcoxon_test_corrected.py (correct
stem-based pairing, two-sided Wilcoxon, r=|Z|/sqrt(N), Holm-Bonferroni).
Adds the DBAT+Combined-vs-baseline comparisons (best model vs baselines).

Run:  set CUDA_VISIBLE_DEVICES=-1   (CPU, so Hybrid doesn't crash)
      python wilcoxon_clean.py --config config.yaml
"""
import argparse, csv, yaml
from pathlib import Path
import numpy as np, torch

from dataset import get_dataloaders
from wilcoxon_test_corrected import (
    get_per_image_iou_dl, get_classical_iou_dict,
    load_baseline_model, load_dbat_model,
    paired_wilcoxon, holm_bonferroni, bonferroni, fmt_p,
)

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device(cfg["project"]["device"] if torch.cuda.is_available() else "cpu")
    pred_thresh = cfg["evaluation"]["threshold"]
    results_dir = Path(cfg["paths"]["results"]); results_dir.mkdir(parents=True, exist_ok=True)
    MIN_PIXELS, ALPHA = 10, 0.05

    loaders_swin = get_dataloaders(cfg, model_type="swin", return_stem=True)
    loaders_unet = get_dataloaders(cfg, model_type="unet", return_stem=True)

    iou = {}
    for name in ["canny","sobel","laplacian"]:
        print(f"  {name}..."); iou[name] = get_classical_iou_dict(cfg, name, pred_thresh, MIN_PIXELS)
    for key, ltype in [("unet","unet"),("swin","swin"),("hybrid","swin")]:
        print(f"  {key}..."); m = load_baseline_model(cfg, key, device)
        if m:
            L = loaders_unet if ltype=="unet" else loaders_swin
            iou[key] = get_per_image_iou_dl(m, L["test"], device, pred_thresh, MIN_PIXELS)
            del m; torch.cuda.empty_cache()
    for lt in ["bwfd","combined"]:
        print(f"  dbat_{lt}..."); m = load_dbat_model(cfg, lt, device)
        if m:
            iou[f"dbat_{lt}"] = get_per_image_iou_dl(m, loaders_swin["test"], device, pred_thresh, MIN_PIXELS)
            del m; torch.cuda.empty_cache()

    comparisons = [
        ("DBAT+Combined vs U-Net",      "dbat_combined", "unet"),
        ("DBAT+Combined vs Swin-Tiny",  "dbat_combined", "swin"),
        ("DBAT+Combined vs Hybrid",     "dbat_combined", "hybrid"),
        ("DBAT+BWFD vs U-Net",          "dbat_bwfd",     "unet"),
        ("DBAT+BWFD vs DBAT+Combined",  "dbat_bwfd",     "dbat_combined"),
    ]
    rows, pvals = [], []
    for label, ka, kb in comparisons:
        if ka not in iou or kb not in iou: print(f"  skip {label}"); continue
        r = paired_wilcoxon(iou[ka], iou[kb], alpha=ALPHA)
        rows.append([label, r]); pvals.append(r["p"])
    pvals = np.array(pvals)
    p_holm, rej = holm_bonferroni(pvals, ALPHA); p_bonf = bonferroni(pvals)

    print(f"\n{'Comparison':<30}{'n':>5}{'medA':>9}{'medB':>9}{'mdiff':>9}{'p':>10}{'p_holm':>9}{'r':>7}{'sig?':>6}")
    print("-"*94)
    out=[]
    for (label,r),ph,pb,rj in zip(rows,p_holm,p_bonf,rej):
        print(f"{label:<30}{r['n_paired']:>5}{r['median_a']:>9.4f}{r['median_b']:>9.4f}{r['median_diff']:>+9.4f}"
              f"{fmt_p(r['p']):>10}{fmt_p(ph):>9}{r['effect_size']:>7.3f}{('Yes' if rj else 'No'):>6}")
        out.append(dict(comparison=label,n_paired=r['n_paired'],n_eff=r['n_eff'],
            median_a=round(r['median_a'],4),median_b=round(r['median_b'],4),
            median_diff=round(r['median_diff'],4),W=round(r['W'],1),z=round(r['z'],3),
            p=r['p'],p_holm=float(ph),p_bonf=float(pb),effect_size=round(r['effect_size'],3),
            effect_label=r['effect_label'],significant_holm=('Yes' if rj else 'No')))
    cp = results_dir/"wilcoxon_clean.csv"
    with open(cp,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print(f"\nSaved -> {cp}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args())
