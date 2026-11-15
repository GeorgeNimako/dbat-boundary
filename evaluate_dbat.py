"""
evaluate_dbat.py
----------------
Full evaluation of DBAT vs all baseline models.

Produces:
  - Complete results table (all models including DBAT)
  - BWFD ablation table (DBAT+BWFD vs DBAT+Combined)
  - Qualitative overlays for DBAT predictions
  - Final thesis results CSV

Usage:
  python evaluate_dbat.py --config config.yaml
  python evaluate_dbat.py --config config.yaml --qualitative 20
"""

import os
import csv
import yaml
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from tqdm import tqdm

from dataset    import get_dataloaders, load_stems, get_val_transforms
from metrics    import compute_metrics, MetricTracker
from dbat       import build_dbat
from bwfd_loss  import build_bwfd_loss

# Import baseline evaluation from existing evaluate.py
from evaluate import (
    evaluate_classical,
    load_model_from_checkpoint,
    evaluate_dl_model,
)


# ─────────────────────────────────────────────
# Load DBAT from checkpoint
# ─────────────────────────────────────────────

def load_dbat_checkpoint(cfg: dict, loss_type: str, device) -> torch.nn.Module:
    model_name = f"dbat_{loss_type}"
    ckpt_path  = Path(cfg["paths"]["checkpoints"]) / f"{model_name}_best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint: {ckpt_path}\n"
            f"Run: python train_dbat.py --config config.yaml --loss {loss_type}"
        )

    model = build_dbat(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Loaded DBAT+{loss_type.upper()} (epoch {ckpt.get('epoch','?')}, "
          f"val IoU={ckpt.get('best_val_iou', 0):.4f})")
    return model


# ─────────────────────────────────────────────
# Qualitative overlay for DBAT
# ─────────────────────────────────────────────

@torch.no_grad()
def generate_dbat_qualitative(model, cfg: dict, device,
                               n_samples: int = 20,
                               save_dir:  str = "results/qualitative_dbat"):
    """Generate side-by-side overlay figures for DBAT predictions."""
    import random
    proc_dir   = cfg["paths"]["processed_data"]
    edge_dir   = cfg["paths"]["edge_maps"]
    test_stems = load_stems(str(Path(proc_dir) / "test.txt"))
    threshold  = cfg["evaluation"]["threshold"]

    random.seed(cfg["project"]["seed"])
    # samples = random.sample(test_stems, min(n_samples, len(test_stems)))

    # replace random.sample with your chosen stems
    samples = [
    "TCGA_DU_6408_19860521_22",   # showcase: DBAT 0.58 vs Swin 0.34
    "TCGA_HT_7881_19981015_31",   # showcase: DBAT 0.56 vs Swin 0.35
    "TCGA_DU_8162_19961029_14",   # showcase: DBAT 0.63 vs Swin 0.43
    "TCGA_FG_A60K_20040224_45",   # clean case: both strong, DBAT best
    "TCGA_DU_5871_19941206_31",   # failure: both miss (for limitations)
    ]
    os.makedirs(save_dir, exist_ok=True)
    tf = get_val_transforms(cfg)

    for stem in tqdm(samples, desc="DBAT Qualitative"):
        image  = np.load(Path(proc_dir) / f"{stem}.npy")
        label  = np.load(Path(edge_dir)  / f"{stem}.npy")
        img_u8 = (image * 255).astype(np.uint8)
        lbl_u8 = (label * 255).astype(np.uint8)

        aug   = tf(image=img_u8, mask=lbl_u8)
        img_t = aug["image"].float().unsqueeze(0) / 255.0
        lbl_t = aug["mask"].float().unsqueeze(0).unsqueeze(0) / 255.0

        img_t = img_t.repeat(1, 3, 1, 1).to(device)
        logits = model(img_t)
        pred   = (torch.sigmoid(logits) > threshold).float().squeeze().cpu().numpy()
        gt     = (lbl_t > 0.5).float().squeeze().numpy()
        mri    = img_t[0, 0].cpu().numpy()

        # Compute per-sample IoU for title annotation
        tp = (pred * gt).sum()
        fp = (pred * (1-gt)).sum()
        fn = ((1-pred) * gt).sum()
        iou = tp / (tp + fp + fn + 1e-6)

        fig = plt.figure(figsize=(14, 3.8))
        gs  = gridspec.GridSpec(1, 4, wspace=0.05)
        titles = ["MRI Scan", "Ground Truth", "DBAT Prediction", "Overlay"]

        for i, ax in enumerate([fig.add_subplot(gs[j]) for j in range(4)]):
            if i == 0:
                ax.imshow(mri,  cmap="gray", vmin=0, vmax=1)
            elif i == 1:
                ax.imshow(gt,   cmap="hot",  vmin=0, vmax=1)
            elif i == 2:
                ax.imshow(pred, cmap="hot",  vmin=0, vmax=1)
            else:
                ax.imshow(mri, cmap="gray", vmin=0, vmax=1)
                overlay = np.zeros((*pred.shape, 4))
                overlay[pred > 0.5] = [1, 0.2, 0.2, 0.8]
                ax.imshow(overlay)
            ax.set_title(titles[i], fontsize=10, fontweight="bold", pad=4)
            ax.axis("off")

        fig.suptitle(f"DBAT+BWFD | Sample: {stem[:30]} | IoU={iou:.3f}",
                     fontsize=9, color="#555", y=1.02)
        plt.savefig(f"{save_dir}/dbat_{stem[:40]}.png",
                    dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()

    print(f"\nDBAT qualitative figures → {save_dir}/")


# ─────────────────────────────────────────────
# Results table printer
# ─────────────────────────────────────────────

def print_full_results_table(all_results: dict):
    metrics = ["precision", "recall", "f1", "iou", "dice"]

    # Define display order
    order = ["canny", "sobel", "laplacian", "unet", "hybrid", "swin",
             "dbat_combined", "dbat_bwfd"]
    labels = {
        "canny":         "Canny (Classical)",
        "sobel":         "Sobel (Classical)",
        "laplacian":     "Laplacian (Classical)",
        "unet":          "U-Net (CNN)",
        "hybrid":        "Hybrid (CNN+Trans.)",
        "swin":          "Swin-Tiny",
        "dbat_combined": "DBAT + BCE+Dice",
        "dbat_bwfd":     "DBAT + BWFD (Proposed)",
    }

    header = f"{'Model':<28}" + "".join(f"{m:>11}" for m in metrics)
    print("\n" + "="*83)
    print("  COMPLETE RESULTS TABLE — Test Set")
    print("  (★ = proposed novel model)")
    print("="*83)
    print(header)
    print("-"*83)

    best_iou = max(v.get("iou", 0) for v in all_results.values())

    for key in order:
        if key not in all_results:
            continue
        stats = all_results[key]
        label = labels.get(key, key)
        marker = " ★" if key == "dbat_bwfd" else "  "
        row = f"{label+marker:<28}"
        for m in metrics:
            val = stats.get(m, 0.0)
            row += f"{val:>11.4f}"
        # Mark best IoU
        if abs(stats.get("iou", 0) - best_iou) < 1e-6:
            row += "  ← BEST"
        print(row)

    print("="*83)


def print_ablation_table(all_results: dict):
    """BWFD ablation: DBAT+Combined vs DBAT+BWFD."""
    metrics = ["precision", "recall", "f1", "iou", "dice"]

    print("\n" + "="*75)
    print("  ABLATION TABLE — Loss Function Comparison on DBAT")
    print("="*75)
    header = f"{'Loss Function':<25}" + "".join(f"{m:>10}" for m in metrics)
    print(header)
    print("-"*75)

    rows = [
        ("DBAT + BCE+Dice",    "dbat_combined"),
        ("DBAT + BWFD (Ours)", "dbat_bwfd"),
    ]
    for label, key in rows:
        if key not in all_results:
            print(f"  {key} not available — run training first")
            continue
        stats = all_results[key]
        row   = f"{label:<25}"
        for m in metrics:
            row += f"{stats.get(m, 0):>10.4f}"
        print(row)

    print("="*75)

    # Compute improvement
    if "dbat_combined" in all_results and "dbat_bwfd" in all_results:
        iou_old = all_results["dbat_combined"].get("iou", 0)
        iou_new = all_results["dbat_bwfd"].get("iou", 0)
        if iou_old > 0:
            improvement = (iou_new - iou_old) / iou_old * 100
            print(f"\n  BWFD improves IoU by {improvement:+.2f}% over BCE+Dice on DBAT")


def save_full_results_csv(all_results: dict, save_path: str):
    metrics = ["precision", "recall", "f1", "iou", "dice"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + metrics)
        for name, stats in all_results.items():
            writer.writerow([name] + [f"{stats.get(m,0):.6f}" for m in metrics])
    print(f"\nFull results saved → {save_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["project"]["device"]
                          if torch.cuda.is_available() else "cpu")
    print(f"\nEvaluating all models on: {device}")

    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # 1. Classical detectors
    print("\n[1] Classical detectors...")
    classical = evaluate_classical(cfg)
    all_results.update(classical)

    # 2. Existing DL baselines
    for model_key in ["unet", "swin", "hybrid"]:
        ckpt = Path(cfg["paths"]["checkpoints"]) / f"{model_key}_best.pt"
        if not ckpt.exists():
            print(f"\n[skip] {model_key} — no checkpoint found")
            continue
        print(f"\n[2] Evaluating {model_key.upper()}...")
        try:
            model   = load_model_from_checkpoint(cfg, model_key, device)
            loaders = get_dataloaders(cfg, model_type=model_key)
            stats   = evaluate_dl_model(model, loaders["test"], device, cfg)
            all_results[model_key] = stats
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")

    # 3. DBAT + Combined loss (ablation)
    dbat_combined_ckpt = Path(cfg["paths"]["checkpoints"]) / "dbat_combined_best.pt"
    if dbat_combined_ckpt.exists():
        print(f"\n[3] Evaluating DBAT + BCE+Dice (ablation)...")
        try:
            model   = load_dbat_checkpoint(cfg, "combined", device)
            loaders = get_dataloaders(cfg, model_type="swin")
            stats   = evaluate_dl_model(model, loaders["test"], device, cfg)
            all_results["dbat_combined"] = stats
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")

    # 4. DBAT + BWFD (main novel model)
    dbat_bwfd_ckpt = Path(cfg["paths"]["checkpoints"]) / "dbat_bwfd_best.pt"
    if dbat_bwfd_ckpt.exists():
        print(f"\n[4] Evaluating DBAT + BWFD (proposed model)...")
        try:
            model   = load_dbat_checkpoint(cfg, "bwfd", device)
            loaders = get_dataloaders(cfg, model_type="swin")
            stats   = evaluate_dl_model(model, loaders["test"], device, cfg)
            all_results["dbat_bwfd"] = stats

            if args.qualitative > 0:
                generate_dbat_qualitative(
                    model, cfg, device,
                    n_samples = args.qualitative,
                    save_dir  = str(results_dir / "qualitative_dbat")
                )
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print(f"\n[!] DBAT+BWFD checkpoint not found.")
        print(f"    Run: python train_dbat.py --config config.yaml --loss bwfd")

    # Print tables
    if all_results:
        print_full_results_table(all_results)
        print_ablation_table(all_results)
        save_full_results_csv(
            all_results,
            str(results_dir / "final_results_with_dbat.csv")
        )

    print(f"\nAll evaluation complete. Files in {results_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DBAT vs All Baselines")
    parser.add_argument("--config",      type=str, default="config.yaml")
    parser.add_argument("--qualitative", type=int, default=20)
    args = parser.parse_args()
    main(args)
