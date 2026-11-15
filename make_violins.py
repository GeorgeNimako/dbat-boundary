"""
make_violins.py
Figure 4.3 — violin plots of per-image IoU distributions for the five trainable models.
Shows density, skewness, and variability (justifying non-parametric testing).
Same n=205 identity-paired tumour-present images as the Wilcoxon analysis and boxplots.

Run:  python make_violins.py --config config.yaml
"""
import argparse, yaml
import numpy as np
import matplotlib.pyplot as plt
import torch
from dataset import get_dataloaders
from wilcoxon_test_corrected import get_per_image_iou_dl, load_baseline_model, load_dbat_model

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L_swin = get_dataloaders(cfg, model_type="swin", return_stem=True)
    L_unet = get_dataloaders(cfg, model_type="unet", return_stem=True)

    iou = {}
    for key, L in [("unet", L_unet), ("swin", L_swin), ("hybrid", L_swin)]:
        m = load_baseline_model(cfg, key, device)
        if m: iou[key] = get_per_image_iou_dl(m, L["test"], device, 0.5, 10); del m; torch.cuda.empty_cache()
    for lt in ["combined", "bwfd"]:
        m = load_dbat_model(cfg, lt, device)
        if m: iou[f"dbat_{lt}"] = get_per_image_iou_dl(m, L_swin["test"], device, 0.5, 10); del m; torch.cuda.empty_cache()

    order  = ["unet","swin","hybrid","dbat_combined","dbat_bwfd"]
    labels = ["U-Net","Swin-Tiny","Hybrid","DBAT+\nBCE+Dice","DBAT+\nBWFD"]
    present= [k for k in order if k in iou]
    shared = sorted(set.intersection(*[set(iou[k]) for k in present]))
    data   = [np.array([iou[k][s] for s in shared]) for k in present]
    lab    = [labels[order.index(k)] for k in present]
    print(f"n = {len(shared)} shared images")
    for k,d in zip(present,data):
        # report skewness so you can cite it as justifying non-parametric tests
        from scipy.stats import skew
        print(f"  {k:14s} median={np.median(d):.4f} mean={d.mean():.4f} skew={skew(d):+.3f}")

    fig, ax = plt.subplots(figsize=(9,5.5))
    parts = ax.violinplot(data, showmedians=True, showextrema=True, widths=0.8)
    colors = ["#cfe0ef","#cfe0ef","#cfe0ef","#cfe0ef","#2c5f8a"]
    for pc,c in zip(parts['bodies'], colors[:len(data)]):
        pc.set_facecolor(c); pc.set_edgecolor("#2c5f8a"); pc.set_alpha(0.85)
    for key in ['cmedians','cmaxes','cmins','cbars']:
        if key in parts: parts[key].set_color("#b22222" if key=='cmedians' else "#2c5f8a")
    ax.set_xticks(range(1,len(lab)+1)); ax.set_xticklabels(lab, fontsize=10)
    ax.set_ylabel("Per-image IoU", fontsize=12); ax.set_ylim(-0.05,1.0)
    ax.set_title(f"Per-image IoU density distributions (n = {len(shared)})", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    import os; os.makedirs("results", exist_ok=True)
    plt.savefig("results/figure_4_3_violins.png", dpi=200, bbox_inches="tight", facecolor="white")
    print("saved -> results/figure_4_3_violins.png")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml")
    main(ap.parse_args())
