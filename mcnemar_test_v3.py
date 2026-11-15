"""
mcnemar_test_v3.py
------------------
McNemar Statistical Significance Test — Version 3
===================================================
Changes from v2:
  1. IoU threshold lowered to 0.1 (appropriate for edge detection)
  2. Only tumour-present slices evaluated (excludes trivially easy empty slices)
  3. Five comparisons instead of three
  4. Bonferroni correction: alpha/5 = 0.01

Five primary comparisons:
  1. DBAT+BWFD vs Canny
  2. DBAT+BWFD vs Swin-Tiny
  3. DBAT+BWFD vs U-Net
  4. DBAT+BWFD vs Hybrid
  5. DBAT+BWFD vs DBAT+BCE+Dice

Usage:
  python mcnemar_test_v3.py --config config.yaml
"""

import os
import csv
import yaml
import argparse
import torch
import numpy as np
import cv2
from pathlib import Path
from scipy.stats import binom, chi2
from tqdm import tqdm

from dataset import get_dataloaders
from dbat    import build_dbat


# ─────────────────────────────────────────────────────
# Per-image IoU correctness — tumour slices only
# ─────────────────────────────────────────────────────

@torch.no_grad()
def get_per_image_correctness(model, loader, device,
                               pred_threshold=0.5,
                               iou_threshold=0.1,
                               min_boundary_pixels=10):
    """
    Run model on test set.
    Returns boolean array — one entry per tumour-present image.
    True = model achieved IoU >= iou_threshold on that image.

    Empty slices (no tumour boundary) are excluded because:
      - All models trivially score high on them
      - They inflate agreement and reduce discordant counts
      - They do not test boundary detection capability

    Args:
        pred_threshold:    sigmoid threshold for binary prediction
        iou_threshold:     minimum IoU to consider image "correct"
        min_boundary_pixels: minimum edge pixels to count as tumour-present
    """
    model.eval()
    correctness   = []
    total_seen    = 0
    tumour_seen   = 0

    for images, masks in tqdm(loader, desc="  Evaluating", leave=False):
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

            correctness.append(iou >= iou_threshold)

    print(f"    Total slices: {total_seen} | "
          f"Tumour-present: {tumour_seen} | "
          f"Correct: {sum(correctness)}/{tumour_seen}")

    return np.array(correctness, dtype=bool)


# ─────────────────────────────────────────────────────
# Classical detector correctness
# ─────────────────────────────────────────────────────

def get_classical_correctness(cfg, detector_name,
                               iou_threshold=0.1,
                               pred_threshold=0.5,
                               min_boundary_pixels=10):
    """
    Compute per-image correctness for classical edge detectors.
    Only evaluates tumour-present slices.
    """
    proc_dir = cfg["paths"]["processed_data"]
    edge_dir = cfg["paths"]["edge_maps"]

    with open(Path(proc_dir) / "test.txt") as f:
        stems = [l.strip() for l in f if l.strip()]

    correctness = []
    total_seen  = 0
    tumour_seen = 0

    for stem in stems:
        total_seen += 1
        img   = np.load(Path(proc_dir) / f"{stem}.npy")
        label = np.load(Path(edge_dir)  / f"{stem}.npy")

        label_flat = (label > 0.5).flatten()

        # Skip empty slices
        if label_flat.sum() < min_boundary_pixels:
            continue

        tumour_seen += 1

        # Convert image to uint8 grayscale
        img_u8 = (img * 255).astype(np.uint8)
        if img_u8.ndim == 3:
            gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_u8

        # Apply detector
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
        else:
            raise ValueError(f"Unknown detector: {detector_name}")

        pred_flat = (pred_raw.flatten() > pred_threshold)

        tp  = (pred_flat * label_flat).sum()
        fp  = (pred_flat * (1 - label_flat)).sum()
        fn  = ((1 - pred_flat) * label_flat).sum()
        iou = tp / (tp + fp + fn + 1e-6)

        correctness.append(iou >= iou_threshold)

    print(f"    Total slices: {total_seen} | "
          f"Tumour-present: {tumour_seen} | "
          f"Correct: {sum(correctness)}/{tumour_seen}")

    return np.array(correctness, dtype=bool)


# ─────────────────────────────────────────────────────
# McNemar test
# ─────────────────────────────────────────────────────

def mcnemar_test(correct_a, correct_b, alpha=0.05):
    """
    McNemar's test comparing Model A vs Model B.
    Exact binomial when b+c < 25, chi-squared otherwise.
    """
    # Align lengths — use minimum length if models evaluated
    # different numbers of tumour slices
    n = min(len(correct_a), len(correct_b))
    correct_a = correct_a[:n]
    correct_b = correct_b[:n]

    n10      = int(np.sum( correct_a & ~correct_b))
    n01      = int(np.sum(~correct_a &  correct_b))
    b_plus_c = n10 + n01

    if b_plus_c == 0:
        return {"n10":0, "n01":0, "b_plus_c":0,
                "p":1.0, "method":"none", "significant":False}

    if b_plus_c < 25:
        p = 2 * min(
            binom.cdf(min(n10, n01), b_plus_c, 0.5),
            1 - binom.cdf(min(n10, n01) - 1, b_plus_c, 0.5)
        )
        method = "exact"
    else:
        chi2_stat = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
        p = 1 - chi2.cdf(chi2_stat, df=1)
        method = "chi2"

    return {
        "n10":       n10,
        "n01":       n01,
        "b_plus_c":  b_plus_c,
        "p":         round(float(p), 4),
        "method":    method,
        "significant": bool(p < alpha),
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
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"dbat_{loss_type}_best.pt"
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

    device        = torch.device(cfg["project"]["device"]
                                 if torch.cuda.is_available() else "cpu")
    pred_thresh   = cfg["evaluation"]["threshold"]
    results_dir   = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    N_COMPARISONS = 5
    ALPHA         = 0.05
    ALPHA_BONF    = round(ALPHA / N_COMPARISONS, 3)
    IOU_THRESHOLD = 0.1
    MIN_PIXELS    = 10

    print(f"\n{'='*68}")
    print(f"  McNemar Statistical Significance Test — Version 3")
    print(f"  Unit: tumour-present images only")
    print(f"  Correctness criterion: IoU >= {IOU_THRESHOLD} per image")
    print(f"  Significance level: alpha = {ALPHA}")
    print(f"  Bonferroni correction: alpha/{N_COMPARISONS} = {ALPHA_BONF}")
    print(f"  Exact test when b+c < 25, chi-squared otherwise")
    print(f"{'='*68}\n")

    loaders_swin = get_dataloaders(cfg, model_type="swin")
    loaders_unet = get_dataloaders(cfg, model_type="unet")

    correctness = {}

    # ── Classical detectors ────────────────────────────
    for name in ["canny", "sobel", "laplacian"]:
        print(f"  {name.capitalize()}...")
        try:
            correctness[name] = get_classical_correctness(
                cfg, name, IOU_THRESHOLD, pred_thresh, MIN_PIXELS)
        except Exception as e:
            print(f"    ERROR: {e}")

    # ── Deep learning baselines ────────────────────────
    for key, loader_type in [("unet","unet"), ("swin","swin"),
                              ("hybrid","swin")]:
        print(f"  {key.upper()}...")
        model = load_baseline_model(cfg, key, device)
        if model:
            loaders = loaders_unet if loader_type == "unet" else loaders_swin
            correctness[key] = get_per_image_correctness(
                model, loaders["test"], device,
                pred_thresh, IOU_THRESHOLD, MIN_PIXELS)
            del model; torch.cuda.empty_cache()

    # ── DBAT variants ──────────────────────────────────
    for loss_type in ["bwfd", "combined"]:
        label = f"dbat_{loss_type}"
        print(f"  DBAT+{loss_type.upper()}...")
        model = load_dbat_model(cfg, loss_type, device)
        if model:
            correctness[label] = get_per_image_correctness(
                model, loaders_swin["test"], device,
                pred_thresh, IOU_THRESHOLD, MIN_PIXELS)
            del model; torch.cuda.empty_cache()

    # ── Five pairwise comparisons ──────────────────────
    if "dbat_bwfd" not in correctness:
        print("\nERROR: DBAT+BWFD not loaded.")
        return

    comparisons = [
        ("DBAT+BWFD vs Canny",         "dbat_bwfd", "canny"),
        ("DBAT+BWFD vs Swin-Tiny",     "dbat_bwfd", "swin"),
        ("DBAT+BWFD vs U-Net",         "dbat_bwfd", "unet"),
        ("DBAT+BWFD vs Hybrid",        "dbat_bwfd", "hybrid"),
        ("DBAT+BWFD vs DBAT+BCE+Dice", "dbat_bwfd", "dbat_combined"),
    ]

    results = []
    print(f"\n{'='*68}")
    print(f"  Pairwise McNemar Tests — Tumour-Present Images")
    print(f"  IoU >= {IOU_THRESHOLD} correctness | Bonferroni alpha = {ALPHA_BONF}")
    print(f"{'='*68}")
    print(f"\n{'Comparison':<35} {'n10':>5} {'n01':>5} {'b+c':>5} "
          f"{'p':>8} {'p_Bonf':>8} {'Sig.':>6}")
    print(f"{'-'*68}")

    for label, key_a, key_b in comparisons:
        if key_b not in correctness:
            print(f"{label:<35} -- skipped")
            continue

        result = mcnemar_test(
            correctness[key_a],
            correctness[key_b],
            alpha=ALPHA
        )

        p_bonf = min(round(result["p"] * N_COMPARISONS, 4), 1.0)
        sig    = "Yes" if p_bonf < ALPHA else "No"

        print(f"{label:<35} "
              f"{result['n10']:>5} "
              f"{result['n01']:>5} "
              f"{result['b_plus_c']:>5} "
              f"{result['p']:>8.4f} "
              f"{p_bonf:>8.4f} "
              f"{sig:>6}")

        results.append({
            "comparison":  label,
            "n10":         result["n10"],
            "n01":         result["n01"],
            "b_plus_c":    result["b_plus_c"],
            "p":           result["p"],
            "p_bonf":      p_bonf,
            "method":      result["method"],
            "significant": sig,
        })

    print(f"{'='*68}")
    print(f"\nn10 = DBAT+BWFD correct, comparison model wrong")
    print(f"n01 = DBAT+BWFD wrong, comparison model correct")
    print(f"p_Bonf = Bonferroni-adjusted p (x{N_COMPARISONS})\n")

    # ── Save results ───────────────────────────────────
    if results:
        csv_path = str(results_dir / "mcnemar_results_v3.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Results saved -> {csv_path}")

        txt_path = str(results_dir / "mcnemar_results_v3.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("McNemar Statistical Significance Test — Version 3\n")
            f.write("=" * 68 + "\n")
            f.write("Reference model: DBAT + BWFD (Proposed)\n")
            f.write(f"Correctness criterion: IoU >= {IOU_THRESHOLD} per image\n")
            f.write(f"Slices evaluated: tumour-present only\n")
            f.write(f"Significance level: alpha = {ALPHA}\n")
            f.write(f"Bonferroni correction: alpha/{N_COMPARISONS} = {ALPHA_BONF}\n")
            f.write(f"Exact test when b+c < 25, chi-squared otherwise\n\n")
            f.write(f"{'Comparison':<35} {'n10':>5} {'n01':>5} {'b+c':>5} "
                    f"{'p':>8} {'p_Bonf':>8} {'Sig.':>6}\n")
            f.write("-" * 68 + "\n")
            for r in results:
                f.write(f"{r['comparison']:<35} "
                        f"{r['n10']:>5} "
                        f"{r['n01']:>5} "
                        f"{r['b_plus_c']:>5} "
                        f"{r['p']:>8.4f} "
                        f"{r['p_bonf']:>8.4f} "
                        f"{r['significant']:>6}\n")
            f.write("=" * 68 + "\n\n")
            f.write("n10 = DBAT+BWFD correct, comparison model wrong\n")
            f.write("n01 = DBAT+BWFD wrong, comparison model correct\n")
            f.write(f"p_Bonf = Bonferroni-adjusted p-value (x{N_COMPARISONS})\n")
            f.write(f"Significant = p_Bonf < {ALPHA}\n")
        print(f"Report saved  -> {txt_path}\n")

    # ── Thesis paragraph ───────────────────────────────
    print("=" * 68)
    print("  READY-TO-USE THESIS PARAGRAPH")
    print("=" * 68)
    print(f"""
To assess statistical significance of DBAT+BWFD improvements,
pairwise McNemar tests were performed on image-level correctness
(IoU >= {IOU_THRESHOLD} per tumour-present image). Empty slices containing
no tumour boundary were excluded as all models trivially achieve
high scores on them, which would otherwise inflate inter-model
agreement and reduce test sensitivity. For each pair of models,
every tumour-present test image was classified as correct or
incorrect, yielding discordant counts n10 (DBAT+BWFD correct,
baseline wrong) and n01 (DBAT+BWFD wrong, baseline correct).
The exact binomial test was used when n10 + n01 < 25; Pearson's
chi-squared statistic with continuity correction was used otherwise.
Bonferroni adjustment was applied across five comparisons
(family-wise alpha = {ALPHA}; adjusted alpha = {ALPHA_BONF}).
Results are reported in Table X.
""")
    print("=" * 68)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="McNemar Test v3 — Tumour-Only Images, 5 Comparisons"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args)
