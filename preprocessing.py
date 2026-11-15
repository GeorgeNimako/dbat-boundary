"""
preprocessing.py
----------------
Full preprocessing pipeline for MRI edge detection thesis.

Steps:
  1. Load raw MRI scans + segmentation masks
  2. Normalize intensity
  3. Resize to 224x224
  4. Apply Gaussian filtering
  5. Generate edge maps from masks via Canny
  6. Save processed images + edge maps
  7. Split into train / val / test sets
  8. Run EDA and report edge pixel statistics

Usage:
  python preprocessing.py --config config.yaml
  python preprocessing.py --config config.yaml --inspect   # visual inspection mode
"""

import os
import cv2
import yaml
import random
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from glob import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
# Core image operations
# ─────────────────────────────────────────────

def load_image_gray(path: str) -> np.ndarray:
    """
    Load any image as grayscale uint8.
    Handles standard PNG/JPG and 16-bit TIFF medical images (TCGA dataset).
    """
    path = str(path)

    # Try standard grayscale load first
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        # Try loading as-is (handles some tif variants)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {path}")

    # Handle 16-bit TIFF: scale down to 8-bit
    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    elif img.dtype == np.float32 or img.dtype == np.float64:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    # If loaded as colour (3 or 4 channel), convert to grayscale
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3
                           else cv2.COLOR_BGRA2GRAY)

    return img


def normalize(img: np.ndarray) -> np.ndarray:
    """
    Normalize to [0, 1] float32.
    Uses per-image min-max to handle scanner variability.
    """
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx - mn > 0:
        img = (img - mn) / (mx - mn)
    return img


def resize(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize to (size x size) using Lanczos for quality."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)


def apply_gaussian(img: np.ndarray, kernel: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Gaussian blur to suppress MRI acquisition noise.
    img must be float32 [0,1].
    """
    # OpenCV GaussianBlur expects uint8 or float32
    blurred = cv2.GaussianBlur(img, (kernel, kernel), sigma)
    return blurred


def generate_edge_map(mask: np.ndarray, low: int = 30, high: int = 100) -> np.ndarray:
    """
    Convert a segmentation mask to a binary edge map using Canny.

    mask: grayscale uint8 (0 = background, >0 = tumor region)
    Returns: binary edge map uint8 (0 or 255)

    NOTE: Canny is applied to the mask directly (not the MRI image),
    so edges trace the annotated tumor boundary — not image intensity edges.
    This is the ground truth for training.
    """
    # Binarize mask (handle multi-class masks)
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    # Light blur first to clean up jagged mask boundaries
    blurred = cv2.GaussianBlur(binary_mask, (3, 3), 0)

    # Canny on the mask
    edges = cv2.Canny(blurred, low, high)

    # Optional: dilate edges 1px so thin boundaries are learnable
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    edges = cv2.dilate(edges, kernel, iterations=1)

    return edges  # uint8, values 0 or 255


def to_binary_label(edge_map: np.ndarray) -> np.ndarray:
    """Convert edge map (0/255) to float32 binary label (0.0/1.0) for training."""
    return (edge_map / 255.0).astype(np.float32)


# ─────────────────────────────────────────────
# Dataset discovery
# ─────────────────────────────────────────────

def discover_dataset(raw_dir: str):
    """
    Discover MRI scan / mask pairs.

    Supports three dataset structures automatically:

    Structure A — separate images/ and masks/ folders:
      data/raw/images/scan.png  +  data/raw/masks/scan.png

    Structure B — TCGA kaggle_3m format (your dataset):
      data/raw/kaggle_3m/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_1.tif
      data/raw/kaggle_3m/TCGA_CS_4941_19960909/TCGA_CS_4941_19960909_1_mask.tif
      Images and masks sit in the SAME patient subfolder.
      Masks are identified by the _mask suffix before the extension.

    Structure C — flat folder with _mask suffix pairs:
      data/raw/scan_001.png  +  data/raw/scan_001_mask.png

    Returns list of (image_path, mask_path) tuples.
    """
    raw = Path(raw_dir)

    # Structure A: separate images/ masks/ folders
    img_dir  = raw / "images"
    mask_dir = raw / "masks"
    if img_dir.exists() and mask_dir.exists():
        images = sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg"))
        pairs = []
        for img_path in images:
            mask_path = mask_dir / (img_path.stem + ".png")
            if mask_path.exists():
                pairs.append((img_path, mask_path))
            else:
                print(f"  [warn] No mask found for {img_path.name} — skipping")
        return pairs

    # Structures B & C: scan all subfolders recursively for tif/png/jpg
    extensions = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    all_files = []
    for ext in extensions:
        all_files.extend(raw.rglob(ext))

    # Split into masks (have _mask suffix) and images
    mask_lookup = {}   # base_stem -> mask_path
    img_files   = []

    for p in all_files:
        stem = p.stem
        if stem.lower().endswith("_mask"):
            base_stem = stem[:-5]  # strip "_mask"
            mask_lookup[base_stem] = p
        else:
            img_files.append(p)

    # Match each image to its mask
    pairs = []
    unmatched = 0
    for img_path in sorted(img_files):
        mask_path = mask_lookup.get(img_path.stem)
        if mask_path is not None:
            pairs.append((img_path, mask_path))
        else:
            unmatched += 1

    if unmatched > 0:
        print(f"  [info] {unmatched} image(s) had no matching _mask file.")
        print(f"         (Normal for scans with no visible tumor region.)")

    return pairs


# ─────────────────────────────────────────────
# Full processing pipeline
# ─────────────────────────────────────────────

def process_pair(img_path, mask_path, cfg: dict) -> dict:
    """
    Process one (image, mask) pair through the full pipeline.
    Returns dict of processed arrays.
    """
    pp = cfg["preprocessing"]
    size = cfg["dataset"]["image_size"]

    # Load
    raw_img  = load_image_gray(img_path)
    raw_mask = load_image_gray(mask_path)

    # Resize
    img_resized  = resize(raw_img,  size)
    mask_resized = resize(raw_mask, size)

    # Normalize image (float32 [0,1])
    img_norm = normalize(img_resized)

    # Gaussian filter on normalized image
    img_filtered = apply_gaussian(
        img_norm,
        kernel=pp["gaussian_kernel"],
        sigma=pp["gaussian_sigma"]
    )

    # Generate edge map from mask (not from filtered image)
    edge_map = generate_edge_map(
        mask_resized,
        low=pp["canny_low"],
        high=pp["canny_high"]
    )
    edge_label = to_binary_label(edge_map)

    return {
        "image":       img_filtered,   # float32 [0,1], shape (224,224)
        "edge_label":  edge_label,     # float32 {0,1}, shape (224,224)
        "mask":        mask_resized,   # uint8, for reference
        "edge_map":    edge_map,       # uint8 0/255, for visualization
    }


def save_processed(result: dict, stem: str, proc_dir: Path, edge_dir: Path):
    """Save processed image and edge label as .npy files for fast loading."""
    np.save(proc_dir / f"{stem}.npy",  result["image"])
    np.save(edge_dir / f"{stem}.npy",  result["edge_label"])


# ─────────────────────────────────────────────
# EDA: edge pixel statistics
# ─────────────────────────────────────────────

def compute_edge_statistics(edge_dir: Path) -> dict:
    """
    Compute edge vs non-edge pixel ratio across the dataset.
    Critical for setting BCE pos_weight in config.
    """
    edge_pixels = 0
    total_pixels = 0
    empty_masks = 0

    npy_files = list(edge_dir.glob("*.npy"))
    for f in tqdm(npy_files, desc="Computing edge statistics"):
        edge = np.load(f)
        e = int(edge.sum())
        t = edge.size
        edge_pixels += e
        total_pixels += t
        if e == 0:
            empty_masks += 1

    non_edge = total_pixels - edge_pixels
    ratio = non_edge / edge_pixels if edge_pixels > 0 else float("inf")

    stats = {
        "total_samples":    len(npy_files),
        "empty_masks":      empty_masks,
        "edge_pixels":      edge_pixels,
        "non_edge_pixels":  non_edge,
        "imbalance_ratio":  ratio,
        "recommended_bce_pos_weight": round(ratio, 2),
    }
    return stats


def print_eda_report(stats: dict, pairs: list):
    print("\n" + "="*55)
    print("  EDA REPORT — Edge Pixel Statistics")
    print("="*55)
    print(f"  Total pairs found:      {len(pairs)}")
    print(f"  Successfully processed: {stats['total_samples']}")
    print(f"  Empty edge maps:        {stats['empty_masks']}")
    print(f"  Edge pixels:            {stats['edge_pixels']:,}")
    print(f"  Non-edge pixels:        {stats['non_edge_pixels']:,}")
    print(f"  Imbalance ratio (1:{stats['imbalance_ratio']:.1f})")
    print()

    ratio = stats["imbalance_ratio"]
    if ratio > 20:
        print(f"  ⚠ HIGH IMBALANCE (1:{ratio:.0f})")
        print(f"  → Set bce_pos_weight: {stats['recommended_bce_pos_weight']} in config.yaml")
        print(f"  → Keep dice_weight: 0.5 or higher")
    elif ratio > 10:
        print(f"  ⚡ MODERATE IMBALANCE (1:{ratio:.0f})")
        print(f"  → Consider bce_pos_weight: {stats['recommended_bce_pos_weight']}")
    else:
        print(f"  ✓ BALANCED (1:{ratio:.0f}) — default config is fine")
    print("="*55 + "\n")


# ─────────────────────────────────────────────
# Visual inspection
# ─────────────────────────────────────────────

def inspect_samples(pairs: list, cfg: dict, n: int = 8, save_path: str = "results/inspection.png"):
    """
    Process and visualize n random pairs.
    Shows: raw MRI | filtered MRI | mask | edge map
    Run this BEFORE full processing to validate Canny thresholds.
    """
    samples = random.sample(pairs, min(n, len(pairs)))
    fig, axes = plt.subplots(n, 4, figsize=(14, n * 3.5))
    fig.suptitle("Preprocessing Inspection — Verify edge maps before full run",
                 fontsize=13, fontweight="bold", y=1.01)

    col_titles = ["Raw MRI", "Filtered MRI", "Segmentation Mask", "Edge Map (Ground Truth)"]
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=10, fontweight="bold")

    for i, (img_path, mask_path) in enumerate(samples):
        result = process_pair(img_path, mask_path, cfg)
        raw = load_image_gray(img_path)

        row = axes[i]
        row[0].imshow(raw,                 cmap="gray");         row[0].axis("off")
        row[1].imshow(result["image"],     cmap="gray");         row[1].axis("off")
        row[2].imshow(result["mask"],      cmap="gray");         row[2].axis("off")
        row[3].imshow(result["edge_map"],  cmap="hot");          row[3].axis("off")

        # Label row with filename
        row[0].set_ylabel(Path(img_path).stem[:20], fontsize=7, rotation=0,
                          labelpad=60, va="center")

        # Report edge density
        density = result["edge_label"].mean() * 100
        row[3].set_xlabel(f"Edge density: {density:.2f}%", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Inspection grid saved → {save_path}")
    print("Review it carefully. If edge maps look noisy or broken, adjust")
    print("canny_low / canny_high in config.yaml before running full preprocessing.\n")


# ─────────────────────────────────────────────
# Dataset split
# ─────────────────────────────────────────────

def split_and_save(stems: list, cfg: dict, save_dir: Path):
    """
    Split stems into train/val/test and save as .txt files.
    Reproducible via seed in config.
    """
    seed = cfg["project"]["seed"]
    tv_split = cfg["dataset"]["val_split"] + cfg["dataset"]["test_split"]
    val_ratio = cfg["dataset"]["val_split"] / tv_split

    train, temp = train_test_split(stems, test_size=tv_split,
                                   random_state=seed, shuffle=True)
    val, test   = train_test_split(temp,  test_size=(1 - val_ratio),
                                   random_state=seed, shuffle=True)

    for split_name, split_list in [("train", train), ("val", val), ("test", test)]:
        out = save_dir / f"{split_name}.txt"
        out.write_text("\n".join(split_list))
        print(f"  {split_name:5s}: {len(split_list):4d} samples → {out}")

    return {"train": train, "val": val, "test": test}


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main(args):
    cfg = load_config(args.config)

    raw_dir   = Path(cfg["paths"]["raw_data"])
    proc_dir  = Path(cfg["paths"]["processed_data"])
    edge_dir  = Path(cfg["paths"]["edge_maps"])

    proc_dir.mkdir(parents=True, exist_ok=True)
    edge_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["results"]).mkdir(parents=True, exist_ok=True)

    # 1. Discover dataset
    print(f"\nScanning {raw_dir} for image/mask pairs...")
    pairs = discover_dataset(str(raw_dir))
    print(f"Found {len(pairs)} valid pairs.\n")

    if len(pairs) == 0:
        print("ERROR: No pairs found. Check your data/raw/ folder structure.")
        print("Expected: data/raw/images/*.png and data/raw/masks/*.png")
        print("Or: paired files with _mask suffix (e.g. scan_001.png / scan_001_mask.png)")
        return

    # 2. Inspect mode — visual QA before full run
    if args.inspect:
        print("Running visual inspection (n=8)...")
        inspect_samples(pairs, cfg, n=8,
                        save_path=str(Path(cfg["paths"]["results"]) / "inspection.png"))
        print("Open results/inspection.png and check edge maps.")
        print("Adjust canny_low / canny_high in config.yaml if needed, then re-run without --inspect.\n")
        return

    # 3. Full preprocessing
    print("Processing all pairs...")
    failed = []
    stems  = []

    for img_path, mask_path in tqdm(pairs, desc="Preprocessing"):
        stem = img_path.stem
        try:
            result = process_pair(img_path, mask_path, cfg)
            save_processed(result, stem, proc_dir, edge_dir)
            stems.append(stem)
        except Exception as e:
            print(f"\n  [SKIP] {stem}: {e}")
            failed.append(stem)

    print(f"\nProcessed: {len(stems)}  Failed: {len(failed)}")

    # 4. EDA — edge statistics
    print("\nComputing edge pixel statistics...")
    stats = compute_edge_statistics(edge_dir)
    print_eda_report(stats, pairs)

    # Save stats for reference
    import json
    stats_path = Path(cfg["paths"]["results"]) / "eda_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"EDA stats saved → {stats_path}")

    # 5. Train / val / test split
    print("\nCreating dataset splits...")
    splits_dir = Path(cfg["paths"]["processed_data"])
    splits = split_and_save(stems, cfg, splits_dir)

    print(f"\n{'='*55}")
    print("  PREPROCESSING COMPLETE")
    print(f"{'='*55}")
    print(f"  Processed images → {proc_dir}")
    print(f"  Edge maps        → {edge_dir}")
    print(f"  Split files      → {splits_dir}/{{train,val,test}}.txt")
    print(f"\n  NEXT STEPS:")
    print(f"  1. Check results/inspection.png (re-run with --inspect if needed)")
    if stats["imbalance_ratio"] > 10:
        print(f"  2. Update config.yaml → training.loss.bce_pos_weight: {stats['recommended_bce_pos_weight']}")
    else:
        print(f"  2. Class balance looks fine — no config changes needed")
    print(f"  3. Run: python train.py --config config.yaml --model swin")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MRI Edge Detection — Preprocessing Pipeline")
    parser.add_argument("--config",  type=str, default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--inspect", action="store_true",
                        help="Run visual inspection only (8 samples) — do this first")
    args = parser.parse_args()
    main(args)
