"""
wilcoxon_test_corrected.py
--------------------------
Wilcoxon Signed-Rank Statistical Significance Test (CORRECTED)

Fixes over the previous version:
  BUG 1 (effect size): r is now computed from the signed-rank z-statistic
        derived from W and its null mean/variance, NOT from norm.ppf(1-p).
        The old approach was circular and produced r = inf whenever p
        rounded to 0.
  BUG 2 (p rounding): p-values are kept at full precision internally and
        only formatted for display. The CSV stores full-precision p.
  BUG 3 (pairing): per-image IoU is stored in a dict keyed by image STEM.
        Paired arrays are built by intersecting stems across the two
        models, so position i is GUARANTEED to be the same image in both
        models. This is required for a valid paired (signed-rank) test.

Multiple-comparison correction:
  Holm-Bonferroni (step-down). Controls the same family-wise error rate
  as Bonferroni but is uniformly more powerful. Applied across all five
  comparisons. Bonferroni is also reported for reference/transparency.

Usage:
  python wilcoxon_test_corrected.py --config config.yaml
"""

import os
import csv
import yaml
import argparse
from pathlib import Path

import torch
import numpy as np
import cv2
from scipy.stats import wilcoxon, norm
from tqdm import tqdm

from dataset import get_dataloaders
from dbat    import build_dbat
from scipy.stats import norm

# ─────────────────────────────────────────────────────
# Per-image IoU  ->  dict keyed by image stem
# ─────────────────────────────────────────────────────
# CRITICAL CHANGE: the loader must yield the image stem alongside the
# tensors so we can key IoU by identity, not by position. If your
# get_dataloaders does not already return stems, see the note at the
# bottom of this file for the one-line dataset change required.

@torch.no_grad()
def get_per_image_iou_dl(model, loader, device,
                          pred_threshold=0.5,
                          min_boundary_pixels=10):
    """
    Returns {stem: iou} for tumour-present slices only.
    Expects loader to yield (images, masks, stems) where stems is a
    list/tuple of length batch_size of unique string identifiers.
    """
    model.eval()
    iou_by_stem = {}

    for batch in tqdm(loader, desc="  IoU", leave=False):
        if len(batch) == 3:
            images, masks, stems = batch
        else:
            raise RuntimeError(
                "Dataloader must yield (images, masks, stems). "
                "See dataset note at bottom of this file.")

        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds  = (torch.sigmoid(logits) > pred_threshold).float()

        for i in range(images.size(0)):
            stem    = stems[i]
            label_i = (masks[i] > 0.5).cpu().numpy().flatten()
            if label_i.sum() < min_boundary_pixels:
                continue
            pred_i = preds[i].cpu().numpy().flatten()
            tp = (pred_i * label_i).sum()
            fp = (pred_i * (1 - label_i)).sum()
            fn = ((1 - pred_i) * label_i).sum()
            iou = tp / (tp + fp + fn + 1e-6)
            iou_by_stem[stem] = float(iou)

    return iou_by_stem


def get_classical_iou_dict(cfg, detector_name,
                           pred_threshold=0.5,
                           min_boundary_pixels=10):
    """
    Returns {stem: iou} for classical detectors, tumour-present only.
    Iterates the SAME test.txt stems, so keys align with the DL models
    once we intersect on stems.
    """
    proc_dir = cfg["paths"]["processed_data"]
    edge_dir = cfg["paths"]["edge_maps"]
    with open(Path(proc_dir) / "test.txt") as f:
        stems = [l.strip() for l in f if l.strip()]

    iou_by_stem = {}
    for stem in stems:
        img   = np.load(Path(proc_dir) / f"{stem}.npy")
        label = np.load(Path(edge_dir) / f"{stem}.npy")
        label_flat = (label > 0.5).flatten()
        if label_flat.sum() < min_boundary_pixels:
            continue

        img_u8 = (img * 255).astype(np.uint8)
        gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY) if img_u8.ndim == 3 else img_u8

        if detector_name == "canny":
            pred_raw = cv2.Canny(gray, 30, 100).astype(np.float32) / 255.0
        elif detector_name == "sobel":
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            pred_raw = np.sqrt(sx**2 + sy**2)
            if pred_raw.max() > 0: pred_raw /= pred_raw.max()
        elif detector_name == "laplacian":
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            pred_raw = np.abs(lap)
            if pred_raw.max() > 0: pred_raw /= pred_raw.max()
        else:
            raise ValueError(detector_name)

        pred_flat = (pred_raw.flatten() > pred_threshold)
        tp = (pred_flat * label_flat).sum()
        fp = (pred_flat * (1 - label_flat)).sum()
        fn = ((1 - pred_flat) * label_flat).sum()
        iou = tp / (tp + fp + fn + 1e-6)
        iou_by_stem[stem] = float(iou)

    return iou_by_stem


# ─────────────────────────────────────────────────────
# Paired Wilcoxon with CORRECT pairing + CORRECT effect size
# ─────────────────────────────────────────────────────

def paired_wilcoxon(iou_a: dict, iou_b: dict, alpha=0.05):
    """
    Paired Wilcoxon signed-rank test on IoU dicts keyed by stem.
    Pairs strictly on shared stems (BUG 3 fix).
    Effect size from the signed-rank z-statistic (BUG 1 fix).
    Full-precision p (BUG 2 fix).
    """
    # --- BUG 3 FIX: pair on identity, not position ---
    shared = sorted(set(iou_a) & set(iou_b))
    a = np.array([iou_a[s] for s in shared], dtype=np.float64)
    b = np.array([iou_b[s] for s in shared], dtype=np.float64)
    n_paired = len(shared)

    diff = a - b
    nonzero = diff[diff != 0]
    n_eff = len(nonzero)

    if n_eff == 0:
        return dict(n_paired=n_paired, n_eff=0, W=0.0, p=1.0,
                    z=0.0, effect_size=0.0, effect_label="negligible",
                    median_a=float(np.median(a)), median_b=float(np.median(b)),
                    median_diff=0.0, note="no nonzero differences")

    # Two-sided statistic for an honest p; direction reported via median_diff.
    # (One-sided is defensible too, but two-sided is the more conservative,
    #  more defensible default for a thesis. Switch alternative if required.)
    W, p = wilcoxon(a, b, alternative="two-sided",
                    zero_method="wilcox", correction=True)

    # --- BUG 1 FIX: z from the signed-rank statistic itself ---
    # Under H0, the signed-rank statistic T has:
    #   mean_T = n(n+1)/4
    #   var_T  = n(n+1)(2n+1)/24      (n = n_eff, ties ignored for the
    #            normal approximation; scipy's W is the smaller rank sum)
    n = n_eff
    mean_T = n * (n + 1) / 4.0
    var_T  = n * (n + 1) * (2 * n + 1) / 24.0
    z = (W - mean_T) / np.sqrt(var_T) if var_T > 0 else 0.0
    effect_size = abs(z) / np.sqrt(n)        # r = |Z| / sqrt(N)

    if   effect_size >= 0.5: lab = "large"
    elif effect_size >= 0.3: lab = "medium"
    elif effect_size >= 0.1: lab = "small"
    else:                    lab = "negligible"

    return dict(
        n_paired=n_paired, n_eff=n_eff,
        W=float(W), p=float(p),                       # full precision
        z=float(z), effect_size=float(effect_size), effect_label=lab,
        median_a=float(np.median(a)), median_b=float(np.median(b)),
        median_diff=float(np.median(diff)),
    )


# ─────────────────────────────────────────────────────
# Holm-Bonferroni step-down correction
# ─────────────────────────────────────────────────────

def holm_bonferroni(pvals, alpha=0.05):
    """
    Returns (adjusted_p, reject) arrays in the ORIGINAL order.
    Adjusted p_(i) = max over k<=i of (m-k+1) * p_(k), capped at 1,
    enforcing monotonicity. reject if adjusted_p < alpha.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)                 # ascending
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)       # enforce monotonic non-decreasing
        adj[idx] = min(running, 1.0)
    reject = adj < alpha
    return adj, reject


def bonferroni(pvals, m=None):
    p = np.asarray(pvals, dtype=float)
    m = m or len(p)
    return np.minimum(p * m, 1.0)


# ─────────────────────────────────────────────────────
# Model loaders (unchanged)
# ─────────────────────────────────────────────────────

def load_baseline_model(cfg, model_key, device):
    from models import build_model
    ckpt = Path(cfg["paths"]["checkpoints"]) / f"{model_key}_best.pt"
    if not ckpt.exists():
        print(f"    No checkpoint for {model_key}"); return None
    model = build_model(cfg, model_key).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    model.eval(); return model


def load_dbat_model(cfg, loss_type, device):
    ckpt = Path(cfg["paths"]["checkpoints"]) / f"dbat_{loss_type}_best.pt"
    if not ckpt.exists():
        print(f"    No checkpoint for dbat_{loss_type}"); return None
    model = build_dbat(cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    model.eval(); return model


# ─────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device      = torch.device(cfg["project"]["device"]
                               if torch.cuda.is_available() else "cpu")
    pred_thresh = cfg["evaluation"]["threshold"]
    results_dir = Path(cfg["paths"]["results"]); results_dir.mkdir(parents=True, exist_ok=True)
    MIN_PIXELS  = 10
    ALPHA       = 0.05

    loaders_swin = get_dataloaders(cfg, model_type="swin", return_stem=True)
    loaders_unet = get_dataloaders(cfg, model_type="unet", return_stem=True)

    iou = {}   # name -> {stem: iou}

    for name in ["canny", "sobel", "laplacian"]:
        print(f"  {name}...")
        iou[name] = get_classical_iou_dict(cfg, name, pred_thresh, MIN_PIXELS)

    for key, ltype in [("unet","unet"), ("swin","swin"), ("hybrid","swin")]:
        print(f"  {key}...")
        m = load_baseline_model(cfg, key, device)
        if m:
            loaders = loaders_unet if ltype == "unet" else loaders_swin
            iou[key] = get_per_image_iou_dl(m, loaders["test"], device, pred_thresh, MIN_PIXELS)
            del m; torch.cuda.empty_cache()

    for loss_type in ["bwfd", "combined"]:
        print(f"  dbat_{loss_type}...")
        m = load_dbat_model(cfg, loss_type, device)
        if m:
            iou[f"dbat_{loss_type}"] = get_per_image_iou_dl(
                m, loaders_swin["test"], device, pred_thresh, MIN_PIXELS)
            del m; torch.cuda.empty_cache()

    if "dbat_bwfd" not in iou:
        print("ERROR: DBAT+BWFD scores unavailable."); return

    comparisons = [
        ("DBAT+BWFD vs Canny",         "dbat_bwfd", "canny"),
        ("DBAT+BWFD vs Swin-Tiny",     "dbat_bwfd", "swin"),
        ("DBAT+BWFD vs U-Net",         "dbat_bwfd", "unet"),
        ("DBAT+BWFD vs Hybrid",        "dbat_bwfd", "hybrid"),
        ("DBAT+BWFD vs DBAT+BCE+Dice", "dbat_bwfd", "dbat_combined"),
    ]

    rows, pvals = [], []
    for label, ka, kb in comparisons:
        if kb not in iou:
            print(f"  skip {label}"); continue
        r = paired_wilcoxon(iou[ka], iou[kb], alpha=ALPHA)
        rows.append([label, r]); pvals.append(r["p"])

    pvals = np.array(pvals)
    p_holm, rej_holm = holm_bonferroni(pvals, ALPHA)
    p_bonf = bonferroni(pvals)

    # report (note: n_paired may differ per comparison; print each)
    print(f"\n{'Comparison':<30}{'n':>5}{'medA':>8}{'medB':>8}{'mdiff':>8}"
          f"{'W':>10}{'p':>10}{'p_holm':>9}{'p_bonf':>9}{'r':>7}{'Holm sig':>9}")
    print("-"*120)
    out = []
    for (label, r), ph, pb, rj in zip(rows, p_holm, p_bonf, rej_holm):
        print(f"{label:<30}{r['n_paired']:>5}{r['median_a']:>8.4f}{r['median_b']:>8.4f}"
              f"{r['median_diff']:>+8.4f}{r['W']:>10.1f}{fmt_p(r['p']):>10}"
              f"{fmt_p(ph):>9}{fmt_p(pb):>9}{r['effect_size']:>7.3f}"
              f"{('Yes' if rj else 'No'):>9}")
        out.append(dict(
            comparison=label, n_paired=r["n_paired"], n_eff=r["n_eff"],
            median_dbat=round(r["median_a"],4), median_base=round(r["median_b"],4),
            median_diff=round(r["median_diff"],4), W=round(r["W"],1),
            z=round(r["z"],3), p=r["p"], p_holm=float(ph), p_bonf=float(pb),
            effect_size=round(r["effect_size"],3), effect_label=r["effect_label"],
            significant_holm=("Yes" if rj else "No"),
        ))

    csv_path = results_dir / "wilcoxon_results_corrected.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"\nSaved -> {csv_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    main(ap.parse_args())


# ──────────────────────────────────────────────────────────────────────
# DATASET NOTE (required for BUG 3 fix)
# ──────────────────────────────────────────────────────────────────────
# The paired test needs each image's identity. Your Dataset.__getitem__
# must return the stem so the DataLoader yields (image, mask, stem).
#
# In your dataset.py, change:
#       return image, mask
# to:
#       return image, mask, stem        # stem = filename without extension
#
# Most datasets already build paths from a stem list, so this is usually
# a one-line change. The default collate_fn batches the string stems into
# a tuple automatically — no custom collate needed.
#
# If you would rather NOT touch dataset.py, the alternative is to make the
# test loader use shuffle=False AND verify every model's loader is built
# from the identical, identically-ordered, identically-filtered stem list,
# then pair by position. That is more fragile; the stem return is safer.
# ──────────────────────────────────────────────────────────────────────
