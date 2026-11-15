"""
make_boxplots.py
Figure 4.2 — boxplots of per-image IoU distributions for the five trainable models,
computed on the tumour-present test images (the same n=205 used in the Wilcoxon analysis).
Uses the verified per-image IoU machinery from wilcoxon_test_corrected.py.

Run:  python make_boxplots.py --config config.yaml
"""
import argparse, yaml
import numpy as np
import matplotlib.pyplot as plt
import torch
from dataset import get_dataloaders
from wilcoxon_test_corrected import (get_per_image_iou_dl, load_baseline_model,
                                     load_dbat_model)

def main(args):
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders_swin = get_dataloaders(cfg, model_type="swin", return_stem=True)
    loaders_unet = get_dataloaders(cfg, model_type="unet", return_stem=True)

    iou = {}  # name -> {stem: iou}

    # deep-learning baselines
    for key, loaders in [("unet", loaders_unet), ("swin", loaders_swin), ("hybrid", loaders_swin)]:
        m = load_baseline_model(cfg, key, device)
        if m:
            iou[key] = get_per_image_iou_dl(m, loaders["test"], device, 0.5, 10)
            del m; torch.cuda.empty_cache()

    # DBAT variants
    for loss_type in ["combined", "bwfd"]:
        m = load_dbat_model(cfg, loss_type, device)
        if m:
            iou[f"dbat_{loss_type}"] = get_per_image_iou_dl(m, loaders_swin["test"], device, 0.5, 10)
            del m; torch.cuda.empty_cache()

    # align on shared stems so every box is over the same images (matches paired test)
    order   = ["unet", "swin", "hybrid", "dbat_combined", "dbat_bwfd"]
    labels  = ["U-Net", "Swin-Tiny", "Hybrid", "DBAT+\nBCE+Dice", "DBAT+\nBWFD"]
    present = [k for k in order if k in iou]
    shared  = set.intersection(*[set(iou[k]) for k in present])
    shared  = sorted(shared)
    data    = [[iou[k][s] for s in shared] for k in present]
    lab     = [labels[order.index(k)] for k in present]
    print(f"n = {len(shared)} shared tumour-present images")
    for k in present:
        arr = np.array([iou[k][s] for s in shared])
        print(f"  {k:14s} median={np.median(arr):.4f}  mean={arr.mean():.4f}")

    # plot
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bp = ax.boxplot(data, labels=lab, patch_artist=True, widths=0.6,
                    medianprops=dict(color="#b22222", linewidth=2),
                    flierprops=dict(marker='o', markersize=3, markerfacecolor='#888',
                                    markeredgecolor='none', alpha=0.5))
    # colour the proposed model differently
    colors = ["#cfe0ef","#cfe0ef","#cfe0ef","#cfe0ef","#2c5f8a"]
    for patch, c in zip(bp['boxes'], colors[:len(data)]):
        patch.set_facecolor(c); patch.set_edgecolor("#2c5f8a")
    for w in bp['whiskers']: w.set_color("#2c5f8a")
    for cpp in bp['caps']:   cpp.set_color("#2c5f8a")

    ax.set_ylabel("Per-image IoU", fontsize=12)
    ax.set_ylim(-0.02, 1.0)
    ax.set_title("Per-image IoU distributions on tumour-present test images "
                 f"(n = {len(shared)})", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.tick_params(labelsize=10)
    plt.tight_layout()
    out = "results/figure_4_2_boxplots.png"
    import os; os.makedirs("results", exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved -> {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml")
    main(ap.parse_args())
