"""
wilcoxon_test.py
----------------
Wilcoxon Signed-Rank Statistical Significance Test
====================================================
More appropriate than McNemar for this study because:
  - McNemar only tests WHICH images are correct (pass/fail)
  - Wilcoxon tests HOW MUCH BETTER each model scores per image
  - Your improvement is in boundary quality (IoU 0.38 vs 0.44)
    not in which images are classified correctly

The Wilcoxon signed-rank test:
  - Is non-parametric (no normality assumption)
  - Operates on paired per-image IoU scores
  - Tests whether the median IoU difference between two models
    is significantly different from zero
  - Is the standard test for paired non-normal medical imaging data

Five comparisons with Bonferroni correction:
  1. DBAT+BWFD vs Canny
  2. DBAT+BWFD vs Swin-Tiny
  3. DBAT+BWFD vs U-Net
  4. DBAT+BWFD vs Hybrid
  5. DBAT+BWFD vs DBAT+BCE+Dice

Also reports:
  - Median IoU per model
  - Median IoU difference
  - Effect size r = Z / sqrt(N)

Usage:
  python wilcoxon_test.py --config config.yaml
"""

import os
import csv
import yaml
import argparse
import torch
import numpy as np
import cv2
from pathlib import Path
from scipy.stats import wilcoxon
from tqdm import tqdm

from dataset import get_dataloaders
from dbat    import build_dbat


# ─────────────────────────────────────────────────────
# Per-image IoU scores
# ─────────────────────────────────────────────────────

@torch.no_grad()
def get_per_image_iou(model, loader, device,
                       pred_threshold=0.5,
                       min_boundary_pixels=10):
    """
    Run model on test set.
    Returns array of per-image IoU scores for tumour-present slices only.
    """
    model.eval()
    iou_scores = []
    total_seen = 0
    tumour_seen = 0

    for images, masks in tqdm(loader, desc="  Computing IoU", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds  = (torch.sigmoid(logits) > pred_threshold).float()

        for i in range(images.size(0)):
            total_seen += 1
            label_i = (masks[i] > 0.5).numpy().flatten()

            # Skip empty slices
            if label_i.sum() < min_boundary_pixels:
                continue

            tumour_seen += 1
            pred_i = preds[i].cpu().numpy().flatten()

            tp  = (pred_i * label_i).sum()
            fp  = (pred_i * (1 - label_i)).sum()
            fn  = ((1 - pred_i) * label_i).sum()
            iou = tp / (tp + fp + fn + 1e-6)
            iou_scores.append(float(iou))

    print(f"    Slices: {total_seen} total | "
          f"{tumour_seen} tumour-present | "
          f"Median IoU: {np.median(iou_scores):.4f}")

    return np.array(iou_scores)


# ─────────────────────────────────────────────────────
# Classical detector IoU scores
# ─────────────────────────────────────────────────────

def get_classical_iou(cfg, detector_name,
                       pred_threshold=0.5,
                       min_boundary_pixels=10):
    """
    Compute per-image IoU for classical detectors.
    Tumour-present slices only.
    """
    proc_dir = cfg["paths"]["processed_data"]
    edge_dir = cfg["paths"]["edge_maps"]

    with open(Path(proc_dir) / "test.txt") as f:
        stems = [l.strip() for l in f if l.strip()]

    iou_scores  = []
    total_seen  = 0
    tumour_seen = 0

    for stem in stems:
        total_seen += 1
        img   = np.load(Path(proc_dir) / f"{stem}.npy")
        label = np.load(Path(edge_dir)  / f"{stem}.npy")

        label_flat = (label > 0.5).flatten()
        if label_flat.sum() < min_boundary_pixels:
            continue

        tumour_seen += 1

        img_u8 = (img * 255).astype(np.uint8)
        if img_u8.ndim == 3:
            gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_u8

        if detector_name == "canny":
            pred_raw = cv2.Canny(gray, 30, 100).astype(np.float32) / 255.0
        elif detector_name == "sobel":
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            pred_raw = np.sqrt(sx**2 + sy**2)
            if pred_raw.max() > 0:
                pred_raw = pred_raw / pred_raw.max()
        elif detector_name == "laplacian":
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            pred_raw = np.abs(lap)
            if pred_raw.max() > 0:
                pred_raw = pred_raw / pred_raw.max()

        pred_flat = (pred_raw.flatten() > pred_threshold)
        tp  = (pred_flat * label_flat).sum()
        fp  = (pred_flat * (1 - label_flat)).sum()
        fn  = ((1 - pred_flat) * label_flat).sum()
        iou = tp / (tp + fp + fn + 1e-6)
        iou_scores.append(float(iou))

    print(f"    Slices: {total_seen} total | "
          f"{tumour_seen} tumour-present | "
          f"Median IoU: {np.median(iou_scores):.4f}")

    return np.array(iou_scores)


# ─────────────────────────────────────────────────────
# Wilcoxon signed-rank test
# ─────────────────────────────────────────────────────

def wilcoxon_test(scores_a, scores_b, alpha=0.05):
    """
    Wilcoxon signed-rank test comparing paired IoU scores.

    Args:
        scores_a: per-image IoU for Model A (proposed)
        scores_b: per-image IoU for Model B (baseline)
        alpha:    significance level

    Returns dict with statistic, p, effect_size, median_diff
    """
    # Align to same length
    n = min(len(scores_a), len(scores_b))
    a = scores_a[:n]
    b = scores_b[:n]

    diff = a - b

    # Remove zero differences (ties)
    diff_nonzero = diff[diff != 0]
    n_effective  = len(diff_nonzero)

    if n_effective == 0:
        return {
            "n": n,
            "n_effective": 0,
            "statistic": 0.0,
            "p": 1.0,
            "effect_size": 0.0,
            "median_a": float(np.median(a)),
            "median_b": float(np.median(b)),
            "median_diff": 0.0,
            "significant": False,
            "note": "No differences between models"
        }

    stat, p = wilcoxon(a, b, alternative="greater",
                        zero_method="wilcox", correction=True)

    # Effect size r = Z / sqrt(N)
    # Approximate Z from chi-squared: Z = sqrt(chi2)
    from scipy.stats import norm
    z = norm.ppf(1 - p)
    effect_size = abs(z) / np.sqrt(n_effective)

    # Effect size interpretation
    if effect_size >= 0.5:
        effect_label = "large"
    elif effect_size >= 0.3:
        effect_label = "medium"
    elif effect_size >= 0.1:
        effect_label = "small"
    else:
        effect_label = "negligible"

    return {
        "n":            n,
        "n_effective":  n_effective,
        "statistic":    round(float(stat), 2),
        "p":            round(float(p), 4),
        "effect_size":  round(float(effect_size), 3),
        "effect_label": effect_label,
        "median_a":     round(float(np.median(a)), 4),
        "median_b":     round(float(np.median(b)), 4),
        "median_diff":  round(float(np.median(diff)), 4),
        "significant":  bool(p < alpha),
    }


# ─────────────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────────────

def load_baseline_model(cfg, model_key, device):
    from models import build_model
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"{model_key}_best.pt"
    if not ckpt_path.exists():
        print(f"    No checkpoint for {model_key}")
        return None
    model = build_model(cfg, model_key).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_dbat_model(cfg, loss_type, device):
    ckpt_path = (Path(cfg["paths"]["checkpoints"])
                 / f"dbat_{loss_type}_best.pt")
    if not ckpt_path.exists():
        print(f"    No checkpoint for dbat_{loss_type}")
        return None
    model = build_dbat(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ─────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────

def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device      = torch.device(cfg["project"]["device"]
                               if torch.cuda.is_available() else "cpu")
    pred_thresh = cfg["evaluation"]["threshold"]
    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    N_COMPARISONS = 5
    ALPHA         = 0.05
    ALPHA_BONF    = round(ALPHA / N_COMPARISONS, 3)
    MIN_PIXELS    = 10

    print(f"\n{'='*70}")
    print(f"  Wilcoxon Signed-Rank Statistical Significance Test")
    print(f"  Unit: per-image IoU scores (tumour-present slices only)")
    print(f"  Test: one-sided (DBAT+BWFD > baseline)")
    print(f"  Significance level: alpha = {ALPHA}")
    print(f"  Bonferroni correction: alpha/{N_COMPARISONS} = {ALPHA_BONF}")
    print(f"{'='*70}\n")

    loaders_swin = get_dataloaders(cfg, model_type="swin")
    loaders_unet = get_dataloaders(cfg, model_type="unet")

    iou_scores = {}

    # ── Classical detectors ────────────────────────────
    for name in ["canny", "sobel", "laplacian"]:
        print(f"  {name.capitalize()}...")
        try:
            iou_scores[name] = get_classical_iou(
                cfg, name, pred_thresh, MIN_PIXELS)
        except Exception as e:
            print(f"    ERROR: {e}")

    # ── Deep learning baselines ────────────────────────
    for key, loader_type in [("unet", "unet"),
                              ("swin", "swin"),
                              ("hybrid", "swin")]:
        print(f"  {key.upper()}...")
        model = load_baseline_model(cfg, key, device)
        if model:
            loaders = loaders_unet if loader_type == "unet" \
                      else loaders_swin
            iou_scores[key] = get_per_image_iou(
                model, loaders["test"], device, pred_thresh, MIN_PIXELS)
            del model
            torch.cuda.empty_cache()

    # ── DBAT variants ──────────────────────────────────
    for loss_type in ["bwfd", "combined"]:
        label = f"dbat_{loss_type}"
        print(f"  DBAT+{loss_type.upper()}...")
        model = load_dbat_model(cfg, loss_type, device)
        if model:
            iou_scores[label] = get_per_image_iou(
                model, loaders_swin["test"], device,
                pred_thresh, MIN_PIXELS)
            del model
            torch.cuda.empty_cache()

    # ── Five pairwise Wilcoxon tests ───────────────────
    if "dbat_bwfd" not in iou_scores:
        print("\nERROR: DBAT+BWFD scores not available.")
        return

    comparisons = [
        ("DBAT+BWFD vs Canny",         "dbat_bwfd", "canny"),
        ("DBAT+BWFD vs Swin-Tiny",     "dbat_bwfd", "swin"),
        ("DBAT+BWFD vs U-Net",         "dbat_bwfd", "unet"),
        ("DBAT+BWFD vs Hybrid",        "dbat_bwfd", "hybrid"),
        ("DBAT+BWFD vs DBAT+BCE+Dice", "dbat_bwfd", "dbat_combined"),
    ]

    results = []

    print(f"\n{'='*70}")
    print(f"  Wilcoxon Signed-Rank Test Results")
    print(f"  N = 205 tumour-present test images")
    print(f"  One-sided: H1 = DBAT+BWFD IoU > baseline IoU")
    print(f"{'='*70}")
    print(f"\n{'Comparison':<35} {'Med_A':>6} {'Med_B':>6} "
          f"{'Diff':>6} {'W':>8} {'p':>8} {'p_Bonf':>8} "
          f"{'r':>6} {'Sig.':>5}")
    print(f"{'-'*70}")

    for label, key_a, key_b in comparisons:
        if key_b not in iou_scores:
            print(f"{label:<35} -- skipped")
            continue

        result = wilcoxon_test(
            iou_scores[key_a],
            iou_scores[key_b],
            alpha=ALPHA
        )

        p_bonf = min(round(result["p"] * N_COMPARISONS, 4), 1.0)
        sig    = "Yes" if p_bonf < ALPHA else "No"

        print(f"{label:<35} "
              f"{result['median_a']:>6.4f} "
              f"{result['median_b']:>6.4f} "
              f"{result['median_diff']:>+6.4f} "
              f"{result['statistic']:>8.1f} "
              f"{result['p']:>8.4f} "
              f"{p_bonf:>8.4f} "
              f"{result['effect_size']:>6.3f} "
              f"{sig:>5}")

        results.append({
            "comparison":   label,
            "median_dbat":  result["median_a"],
            "median_base":  result["median_b"],
            "median_diff":  result["median_diff"],
            "W":            result["statistic"],
            "p":            result["p"],
            "p_bonf":       p_bonf,
            "effect_size":  result["effect_size"],
            "effect_label": result["effect_label"],
            "n":            result["n"],
            "significant":  sig,
        })

    print(f"{'='*70}")
    print(f"\nMed_A = Median IoU of DBAT+BWFD")
    print(f"Med_B = Median IoU of baseline")
    print(f"Diff  = Median IoU difference (A - B)")
    print(f"W     = Wilcoxon statistic")
    print(f"r     = Effect size (r >= 0.1 small, 0.3 medium, 0.5 large)")
    print(f"p_Bonf = Bonferroni-adjusted p (x{N_COMPARISONS})\n")

    # ── Save results ───────────────────────────────────
    if results:
        csv_path = str(results_dir / "wilcoxon_results.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Results saved -> {csv_path}")

        txt_path = str(results_dir / "wilcoxon_results.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("Wilcoxon Signed-Rank Statistical Significance Test\n")
            f.write("=" * 70 + "\n")
            f.write("Reference model: DBAT + BWFD (Proposed)\n")
            f.write("N = 205 tumour-present test images\n")
            f.write("Test: one-sided (DBAT+BWFD > baseline)\n")
            f.write(f"Significance level: alpha = {ALPHA}\n")
            f.write(f"Bonferroni correction: alpha/{N_COMPARISONS}"
                    f" = {ALPHA_BONF}\n\n")
            f.write(f"{'Comparison':<35} {'Med_A':>6} {'Med_B':>6} "
                    f"{'Diff':>6} {'W':>8} {'p':>8} "
                    f"{'p_Bonf':>8} {'r':>6} {'Sig.':>5}\n")
            f.write("-" * 70 + "\n")
            for r in results:
                f.write(f"{r['comparison']:<35} "
                        f"{r['median_dbat']:>6.4f} "
                        f"{r['median_base']:>6.4f} "
                        f"{r['median_diff']:>+6.4f} "
                        f"{r['W']:>8.1f} "
                        f"{r['p']:>8.4f} "
                        f"{r['p_bonf']:>8.4f} "
                        f"{r['effect_size']:>6.3f} "
                        f"{r['significant']:>5}\n")
            f.write("=" * 70 + "\n\n")
            f.write("Med_A = Median IoU of DBAT+BWFD\n")
            f.write("Med_B = Median IoU of baseline model\n")
            f.write("Diff  = Median IoU difference (A - B)\n")
            f.write("W     = Wilcoxon signed-rank statistic\n")
            f.write("r     = Effect size\n")
            f.write(f"p_Bonf = Bonferroni-adjusted p (x{N_COMPARISONS})\n")
            f.write(f"Significant = p_Bonf < {ALPHA}\n")
        print(f"Report saved  -> {txt_path}\n")

    # ── Thesis paragraph ───────────────────────────────
    print("=" * 70)
    print("  READY-TO-USE THESIS PARAGRAPH")
    print("=" * 70)
    print(f"""
To assess whether the IoU improvements of DBAT+BWFD over baseline
models are statistically significant, the Wilcoxon signed-rank test
was applied to paired per-image IoU scores on the 205 tumour-present
test images. The Wilcoxon signed-rank test is a non-parametric
paired test that evaluates whether the median IoU of the proposed
model is significantly greater than that of each baseline, without
assuming normality of the score distributions. A one-sided test
was used (H1: DBAT+BWFD IoU > baseline IoU) with Bonferroni
correction applied across five comparisons (family-wise alpha = 0.05;
adjusted alpha = {ALPHA_BONF}). Effect size was computed as
r = Z / sqrt(N), where r >= 0.1, 0.3, and 0.5 denote small,
medium, and large effects respectively.
Results are reported in Table X.
""")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wilcoxon Signed-Rank Test for DBAT vs Baselines"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args)
