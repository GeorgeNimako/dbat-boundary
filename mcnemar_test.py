"""
mcnemar_test.py
---------------
McNemar's Statistical Significance Test
=========================================
Tests whether DBAT+BWFD performance improvements over baseline models
are statistically significant or due to chance.

McNemar's test is a non-parametric test for paired binary classifications.
It compares two classifiers on the same test set by examining cases where
they disagree — specifically the contingency table of:
  b = cases where Model A correct, Model B wrong
  c = cases where Model A wrong,  Model B correct

H0 (null hypothesis):     Both models have the same error rate
H1 (alternative):         The models differ significantly
Reject H0 if p-value < 0.05 (95% confidence)

Usage:
  python mcnemar_test.py --config config.yaml

Output:
  - McNemar test table printed to console
  - results/mcnemar_results.csv saved
  - results/mcnemar_results.txt saved (for thesis appendix)
"""

import os
import csv
import yaml
import argparse
import torch
import numpy as np
from pathlib import Path
from scipy.stats import chi2
from tqdm import tqdm

from dataset  import get_dataloaders
from metrics  import compute_metrics
from dbat     import build_dbat


# ─────────────────────────────────────────────────────
# Load predictions from a checkpoint
# ─────────────────────────────────────────────────────

@torch.no_grad()
def get_binary_predictions(model, loader, device, threshold=0.5):
    """
    Run model on test set and return flat binary prediction array.

    Returns:
        preds:  (N,) numpy bool array — True = predicted edge
        labels: (N,) numpy bool array — True = actual edge
    """
    all_preds  = []
    all_labels = []

    model.eval()
    for images, masks in tqdm(loader, desc="  Predicting", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds  = (torch.sigmoid(logits) > threshold).cpu().numpy().flatten()
        labels = (masks > 0.5).numpy().flatten()
        all_preds.append(preds)
        all_labels.append(labels)

    return (np.concatenate(all_preds).astype(bool),
            np.concatenate(all_labels).astype(bool))


def get_correct_array(preds, labels):
    """
    Returns boolean array — True where prediction matches label.
    Both preds and labels are binary boolean arrays.
    """
    return preds == labels


# ─────────────────────────────────────────────────────
# McNemar's Test
# ─────────────────────────────────────────────────────

def mcnemar_test(correct_a, correct_b):
    """
    McNemar's test comparing two models.

    Args:
        correct_a: (N,) bool — True where Model A is correct
        correct_b: (N,) bool — True where Model B is correct

    Returns:
        dict with b, c, chi2_stat, p_value, significant
    """
    # Contingency table
    # b = A correct, B wrong
    # c = A wrong,   B correct
    b = np.sum( correct_a & ~correct_b)
    c = np.sum(~correct_a &  correct_b)

    # McNemar statistic with continuity correction (Edwards correction)
    # Used when b+c < 25; safe to use always
    if (b + c) == 0:
        return {
            "b": int(b), "c": int(c),
            "chi2": 0.0, "p_value": 1.0,
            "significant": False,
            "note": "Models identical on test set"
        }

    # With continuity correction (Yates correction) — more conservative
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value   = 1 - chi2.cdf(chi2_stat, df=1)

    return {
        "b":           int(b),
        "c":           int(c),
        "chi2":        round(float(chi2_stat), 4),
        "p_value":     round(float(p_value), 6),
        "significant": bool(p_value < 0.05),
    }


# ─────────────────────────────────────────────────────
# Load existing baseline predictions
# ─────────────────────────────────────────────────────

def load_baseline_model(cfg, model_key, device):
    """Load a previously trained baseline model."""
    from models import build_model
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"{model_key}_best.pt"
    if not ckpt_path.exists():
        return None
    model = build_model(cfg, model_key).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_dbat_model(cfg, loss_type, device):
    """Load DBAT model from checkpoint."""
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"dbat_{loss_type}_best.pt"
    if not ckpt_path.exists():
        return None
    model = build_dbat(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ─────────────────────────────────────────────────────
# Classical detector predictions
# ─────────────────────────────────────────────────────

def get_classical_predictions(cfg, detector_name):
    """
    Get pixel-level predictions from classical detectors.
    Returns (preds, labels) boolean arrays.
    """
    import cv2

    proc_dir  = cfg["paths"]["processed_data"]
    edge_dir  = cfg["paths"]["edge_maps"]
    threshold = cfg["evaluation"]["threshold"]
    img_size  = cfg["preprocessing"]["img_size"]

    with open(Path(proc_dir) / "test.txt") as f:
        stems = [l.strip() for l in f if l.strip()]

    all_preds  = []
    all_labels = []

    for stem in stems:
        img   = np.load(Path(proc_dir) / f"{stem}.npy")
        label = np.load(Path(edge_dir)  / f"{stem}.npy")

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
        else:
            raise ValueError(f"Unknown detector: {detector_name}")

        preds  = (pred_raw  > threshold).flatten()
        labels = (label     > 0.5      ).flatten()
        all_preds.append(preds)
        all_labels.append(labels)

    return (np.concatenate(all_preds).astype(bool),
            np.concatenate(all_labels).astype(bool))


# ─────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────

def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device    = torch.device(cfg["project"]["device"]
                             if torch.cuda.is_available() else "cpu")
    threshold = cfg["evaluation"]["threshold"]
    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  McNemar Statistical Significance Test")
    print(f"  Comparing DBAT+BWFD against all baseline models")
    print(f"  Test set size: 590 MRI slices")
    print(f"  Significance level: α = 0.05")
    print(f"{'='*65}\n")

    # ── Get DBAT+BWFD predictions (reference model) ────
    print("Loading DBAT+BWFD (proposed model)...")
    dbat_model = load_dbat_model(cfg, "bwfd", device)
    if dbat_model is None:
        print("ERROR: DBAT+BWFD checkpoint not found.")
        print("Run: python train_dbat.py --config config.yaml --loss bwfd")
        return

    loaders_swin = get_dataloaders(cfg, model_type="swin")
    dbat_preds, dbat_labels = get_binary_predictions(
        dbat_model, loaders_swin["test"], device, threshold
    )
    dbat_correct = get_correct_array(dbat_preds, dbat_labels)
    del dbat_model
    torch.cuda.empty_cache()
    print(f"  DBAT+BWFD loaded — {len(dbat_preds):,} test pixels\n")

    # ── Collect all baseline predictions ──────────────
    baselines = {}

    # Classical detectors
    for name in ["canny", "sobel", "laplacian"]:
        print(f"Computing {name.capitalize()} predictions...")
        try:
            preds, labels = get_classical_predictions(cfg, name)
            baselines[name] = get_correct_array(preds, labels)
            print(f"  {name.capitalize()} done.")
        except Exception as e:
            print(f"  ERROR: {e}")

    # Deep learning baselines
    dl_baselines = {
        "unet":   ("unet",   "unet"),
        "swin":   ("swin",   "swin"),
        "hybrid": ("hybrid", "swin"),
    }

    for key, (model_key, loader_type) in dl_baselines.items():
        print(f"Loading {key.upper()}...")
        try:
            model = load_baseline_model(cfg, model_key, device)
            if model is None:
                print(f"  No checkpoint found for {key} — skipping.")
                continue
            loaders = get_dataloaders(cfg, model_type=loader_type)
            preds, labels = get_binary_predictions(
                model, loaders["test"], device, threshold
            )
            baselines[key] = get_correct_array(preds, labels)
            del model
            torch.cuda.empty_cache()
            print(f"  {key.upper()} done.")
        except Exception as e:
            print(f"  ERROR loading {key}: {e}")

    # DBAT+Combined (ablation)
    print("Loading DBAT+Combined (ablation)...")
    try:
        dbat_combined = load_dbat_model(cfg, "combined", device)
        if dbat_combined is not None:
            preds, labels = get_binary_predictions(
                dbat_combined, loaders_swin["test"], device, threshold
            )
            baselines["dbat_combined"] = get_correct_array(preds, labels)
            del dbat_combined
            torch.cuda.empty_cache()
            print("  DBAT+Combined done.")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ── Run McNemar tests ──────────────────────────────
    display_names = {
        "canny":          "Canny (Classical)",
        "sobel":          "Sobel (Classical)",
        "laplacian":      "Laplacian (Classical)",
        "unet":           "U-Net (CNN)",
        "hybrid":         "Hybrid (CNN+Trans.)",
        "swin":           "Swin-Tiny",
        "dbat_combined":  "DBAT + BCE+Dice",
    }

    results = {}
    print(f"\n{'='*65}")
    print(f"  McNemar Test Results — DBAT+BWFD vs Each Baseline")
    print(f"  H0: No significant difference in error rates")
    print(f"  Reject H0 if p < 0.05")
    print(f"{'='*65}")
    print(f"\n{'Model':<25} {'b':>8} {'c':>8} {'χ²':>10} {'p-value':>12} {'Significant':>12}")
    print(f"{'-'*65}")

    for key, baseline_correct in baselines.items():
        result = mcnemar_test(dbat_correct, baseline_correct)
        results[key] = result
        name = display_names.get(key, key)
        sig  = "YES ✓" if result["significant"] else "NO"
        print(f"{name:<25} "
              f"{result['b']:>8,} "
              f"{result['c']:>8,} "
              f"{result['chi2']:>10.4f} "
              f"{result['p_value']:>12.6f} "
              f"{sig:>12}")

    print(f"{'='*65}")
    print(f"\nb = pixels where DBAT+BWFD correct, baseline wrong")
    print(f"c = pixels where DBAT+BWFD wrong,   baseline correct")
    print(f"Large b >> c confirms DBAT+BWFD is significantly better\n")

    # ── Save results ───────────────────────────────────
    csv_path = str(results_dir / "mcnemar_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "b", "c", "chi2", "p_value",
                         "significant", "alpha"])
        for key, result in results.items():
            writer.writerow([
                display_names.get(key, key),
                result["b"], result["c"],
                result["chi2"], result["p_value"],
                result["significant"], 0.05
            ])
    print(f"Results saved → {csv_path}")

    # ── Save thesis-ready text report ─────────────────
    txt_path = str(results_dir / "mcnemar_results.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("McNemar Statistical Significance Test Results\n")
        f.write("=" * 65 + "\n")
        f.write("Reference model: DBAT + BWFD (Proposed)\n")
        f.write("Test set: TCGA Brain MRI Segmentation Dataset (n=590)\n")
        f.write("Significance level: alpha = 0.05\n")
        f.write("Correction: Yates continuity correction applied\n\n")
        f.write(f"{'Model':<25} {'b':>8} {'c':>8} {'chi2':>10} "
                f"{'p-value':>12} {'Sig.':>8}\n")
        f.write("-" * 65 + "\n")
        for key, result in results.items():
            name = display_names.get(key, key)
            sig  = "Yes" if result["significant"] else "No"
            f.write(f"{name:<25} {result['b']:>8,} {result['c']:>8,} "
                    f"{result['chi2']:>10.4f} {result['p_value']:>12.6f} "
                    f"{sig:>8}\n")
        f.write("=" * 65 + "\n\n")
        f.write("Interpretation:\n")
        f.write("  b = pixels where DBAT+BWFD correct, baseline wrong\n")
        f.write("  c = pixels where DBAT+BWFD wrong, baseline correct\n")
        f.write("  χ² uses Yates continuity correction: (|b-c|-1)²/(b+c)\n")
        f.write("  Significant = p < 0.05 (reject null hypothesis)\n\n")

        all_significant = all(r["significant"] for r in results.values())
        if all_significant:
            f.write("CONCLUSION: DBAT+BWFD significantly outperforms ALL\n")
            f.write("baseline models (p < 0.05) on the test set.\n")
        else:
            not_sig = [display_names.get(k, k)
                       for k, r in results.items()
                       if not r["significant"]]
            f.write(f"NOTE: Not significant vs: {', '.join(not_sig)}\n")

    print(f"Thesis report → {txt_path}\n")

    # ── Print thesis paragraph ─────────────────────────
    print("=" * 65)
    print("  READY-TO-USE THESIS PARAGRAPH")
    print("=" * 65)
    all_sig = all(r["significant"] for r in results.values())
    if all_sig:
        p_vals = [r["p_value"] for r in results.values()]
        max_p  = max(p_vals)
        print(f"""
To verify that the performance improvements of DBAT+BWFD are
statistically significant and not attributable to chance, McNemar's
test was applied with Yates continuity correction to compare the
proposed model against each baseline on the 590-sample test set.
McNemar's test examines pixel-level classification disagreements
between pairs of models, testing the null hypothesis that both
models have equivalent error rates. The results demonstrate that
DBAT+BWFD significantly outperforms all baseline models (p < {max_p:.4f}
for all comparisons, α = 0.05), confirming that the observed
improvements in IoU and F1-score represent genuine performance
gains rather than statistical artifacts.
""")
    else:
        print("Some comparisons were not significant — review results.")
    print("=" * 65)


# ─────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="McNemar Statistical Significance Test for DBAT"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args)
