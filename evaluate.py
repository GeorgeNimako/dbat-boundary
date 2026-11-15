"""
evaluate.py
-----------
Full evaluation pipeline for MRI edge detection thesis.

  - Runs inference on test set with best checkpoint
  - Computes all metrics: Precision, Recall, F1, IoU, Dice
  - Generates qualitative edge overlay visualizations
  - Saves results table to CSV for thesis writeup
  - Supports comparison across multiple models

Usage:
  python evaluate.py --config config.yaml --model swin
  python evaluate.py --config config.yaml --model all   # compare all trained models
  python evaluate.py --config config.yaml --model swin --qualitative 20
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

from dataset import get_dataloaders, MRIEdgeDataset, load_stems, get_val_transforms
from models  import build_model, ClassicalDetectors
from metrics import compute_metrics, MetricTracker


# ─────────────────────────────────────────────
# Load model from checkpoint
# ─────────────────────────────────────────────

def load_model_from_checkpoint(cfg: dict, model_type: str, device) -> torch.nn.Module:
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"{model_type}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found: {ckpt_path}\n"
            f"Run: python train.py --config config.yaml --model {model_type}"
        )
    model = build_model(cfg, model_type).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Loaded {model_type} checkpoint (epoch {ckpt.get('epoch','?')}, "
          f"val IoU={ckpt.get('best_val_iou', 0):.4f})")
    return model


# ─────────────────────────────────────────────
# Deep learning model evaluation
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate_dl_model(model, loader, device, cfg) -> dict:
    """Run inference on test loader and aggregate metrics."""
    tracker   = MetricTracker()
    threshold = cfg["evaluation"]["threshold"]

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        metrics = compute_metrics(logits, labels, threshold)
        tracker.update(metrics, n=images.size(0))

    return tracker.summary()


# ─────────────────────────────────────────────
# Classical detector evaluation
# ─────────────────────────────────────────────

def evaluate_classical(cfg: dict) -> dict:
    """
    Evaluate Canny, Sobel, Laplacian on test set.
    Returns dict of detector_name → metrics_dict.
    """
    proc_dir  = cfg["paths"]["processed_data"]
    edge_dir  = cfg["paths"]["edge_maps"]
    test_stems = load_stems(str(Path(proc_dir) / "test.txt"))
    threshold  = cfg["evaluation"]["threshold"]
    detectors  = ClassicalDetectors()

    results = {}
    for name in ["canny", "sobel", "laplacian"]:
        tracker = MetricTracker()
        for stem in tqdm(test_stems, desc=f"Classical/{name}"):
            image = np.load(Path(proc_dir) / f"{stem}.npy")  # (H,W) float32
            label = np.load(Path(edge_dir)  / f"{stem}.npy") # (H,W) float32 {0,1}

            # Run detector
            if name == "canny":
                pp = cfg["preprocessing"]
                pred = detectors.canny(image, pp["canny_low"], pp["canny_high"])
            elif name == "sobel":
                pred = detectors.sobel(image)
            else:
                pred = detectors.laplacian(image)

            # Convert to tensors for shared metric function
            pred_t  = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0)    # (1,1,H,W)
            label_t = torch.from_numpy(label).unsqueeze(0).unsqueeze(0)   # (1,1,H,W)

            # Classical outputs are already binary — pass as "logits" via logit transform
            # Use a large value to represent 1.0, small for 0.0 (avoids sigmoid issues)
            logit_pred = torch.where(pred_t > 0.5,
                                     torch.tensor(10.0),
                                     torch.tensor(-10.0))
            metrics = compute_metrics(logit_pred, label_t, threshold)
            tracker.update(metrics)

        results[name] = tracker.summary()

    return results


# ─────────────────────────────────────────────
# Qualitative visualization
# ─────────────────────────────────────────────

@torch.no_grad()
def generate_qualitative(model, cfg: dict, model_type: str, device,
                         n_samples: int = 10, save_dir: str = "results/qualitative"):
    """
    Generate side-by-side comparison figures:
    MRI scan | Ground truth edges | Predicted edges | Overlay

    These go directly into the thesis.
    """
    proc_dir   = cfg["paths"]["processed_data"]
    edge_dir   = cfg["paths"]["edge_maps"]
    test_stems = load_stems(str(Path(proc_dir) / "test.txt"))
    threshold  = cfg["evaluation"]["threshold"]
    three_ch   = model_type in {"swin", "hybrid", "vit"}

    import random
    random.seed(cfg["project"]["seed"])
    samples = random.sample(test_stems, min(n_samples, len(test_stems)))

    os.makedirs(save_dir, exist_ok=True)
    tf = get_val_transforms(cfg)

    for stem in tqdm(samples, desc="Qualitative"):
        # Load
        image = np.load(Path(proc_dir) / f"{stem}.npy")
        label = np.load(Path(edge_dir)  / f"{stem}.npy")
        image_u8 = (image * 255).astype(np.uint8)
        label_u8 = (label * 255).astype(np.uint8)

        # Augment (val transform = resize only)
        aug = tf(image=image_u8, mask=label_u8)
        img_t   = aug["image"].float().unsqueeze(0) / 255.0   # (1,1,H,W)
        label_t = aug["mask"].float().unsqueeze(0).unsqueeze(0) / 255.0  # (1,1,H,W)

        if three_ch:
            img_t = img_t.repeat(1, 3, 1, 1)

        img_t = img_t.to(device)
        logits = model(img_t)
        pred   = (torch.sigmoid(logits) > threshold).float().squeeze().cpu().numpy()
        gt     = (label_t > 0.5).float().squeeze().numpy()
        mri    = img_t[0, 0].cpu().numpy() if img_t.shape[1] == 1 else \
                 img_t[0, 0].cpu().numpy()  # use first channel for display

        # Figure
        fig = plt.figure(figsize=(14, 3.8))
        gs  = gridspec.GridSpec(1, 4, wspace=0.05)

        titles = ["MRI Scan", "Ground Truth Edges", "Predicted Edges", "Overlay"]
        data   = [
            (mri,   "gray", 1.0),
            (gt,    "hot",  1.0),
            (pred,  "hot",  1.0),
            (None,  None,   1.0),  # composite
        ]

        for i, (ax_data, cmap, alpha) in enumerate(data):
            ax = fig.add_subplot(gs[i])
            if i < 3:
                ax.imshow(ax_data, cmap=cmap, vmin=0, vmax=1)
            else:
                # Overlay: MRI in gray, predicted edges in red
                ax.imshow(mri, cmap="gray", vmin=0, vmax=1)
                overlay = np.zeros((*pred.shape, 4))
                overlay[pred > 0.5] = [1, 0.2, 0.2, 0.8]  # red with alpha
                ax.imshow(overlay)
            ax.set_title(titles[i], fontsize=10, fontweight="bold", pad=4)
            ax.axis("off")

        fig.suptitle(f"Model: {model_type.upper()} | Sample: {stem[:30]}",
                     fontsize=9, color="#555", y=1.02)
        plt.savefig(f"{save_dir}/{model_type}_{stem[:40]}.png",
                    dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()

    print(f"\nQualitative figures saved → {save_dir}/")
    print(f"Use these directly in your thesis (Chapter 4 — Results).")


# ─────────────────────────────────────────────
# Results table
# ─────────────────────────────────────────────

def print_results_table(all_results: dict):
    """Print a formatted comparison table for thesis Chapter 4."""
    metrics = ["precision", "recall", "f1", "iou", "dice"]

    header = f"{'Model':<18}" + "".join(f"{m:>10}" for m in metrics)
    print("\n" + "="*68)
    print("  RESULTS TABLE — Test Set")
    print("="*68)
    print(header)
    print("-"*68)

    # Sort by IoU descending
    sorted_results = sorted(all_results.items(),
                            key=lambda x: x[1].get("iou", 0), reverse=True)

    for name, stats in sorted_results:
        row = f"{name:<18}"
        for m in metrics:
            val = stats.get(m, 0.0)
            row += f"{val:>10.4f}"
        print(row)

    print("="*68)
    best_name, best_stats = sorted_results[0]
    print(f"\n  Best model: {best_name.upper()} (IoU={best_stats.get('iou',0):.4f})")


def save_results_csv(all_results: dict, save_path: str):
    metrics = ["precision", "recall", "f1", "iou", "dice"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + metrics)
        for name, stats in all_results.items():
            writer.writerow([name] + [f"{stats.get(m,0):.6f}" for m in metrics])
    print(f"\nResults table saved → {save_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["project"]["device"] if torch.cuda.is_available()
                          else "cpu")
    print(f"\nEvaluating on: {device}")

    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # Classical detectors (always evaluated — they're the baseline)
    print("\n[1/3] Evaluating classical detectors...")
    classical_results = evaluate_classical(cfg)
    all_results.update(classical_results)

    # Deep learning models
    dl_models = (["unet", "swin", "hybrid"]
                 if args.model == "all"
                 else [args.model])

    for i, model_type in enumerate(dl_models, 2):
        ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"{model_type}_best.pt"
        if not ckpt_path.exists():
            print(f"\n[{i}] Skipping {model_type} — no checkpoint found.")
            continue

        print(f"\n[{i}] Evaluating {model_type.upper()}...")
        try:
            model   = load_model_from_checkpoint(cfg, model_type, device)
            loaders = get_dataloaders(cfg, model_type=model_type)
            stats   = evaluate_dl_model(model, loaders["test"], device, cfg)
            all_results[model_type] = stats

            # Qualitative figures
            if args.qualitative > 0:
                save_dir = str(results_dir / "qualitative")
                generate_qualitative(model, cfg, model_type, device,
                                     n_samples=args.qualitative,
                                     save_dir=save_dir)
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR evaluating {model_type}: {e}")

    # Output
    if all_results:
        print_results_table(all_results)
        save_results_csv(all_results,
                         str(results_dir / "test_results.csv"))
        print(f"\nAll done. Files in {results_dir}/")
    else:
        print("\nNo results to report. Train at least one model first.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MRI Edge Detection Models")
    parser.add_argument("--config",      type=str, default="config.yaml")
    parser.add_argument("--model",       type=str, default="all",
                        help="Model to evaluate: unet | swin | hybrid | all")
    parser.add_argument("--qualitative", type=int, default=10,
                        help="Number of qualitative samples to visualize (0 to skip)")
    args = parser.parse_args()
    main(args)
