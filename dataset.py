"""
dataset.py
----------
PyTorch Dataset and DataLoader factory for MRI edge detection.

Handles:
  - Loading preprocessed .npy image/edge_label pairs
  - Albumentations augmentation pipeline (train only)
  - Grayscale → 3-channel replication for pretrained transformer models
  - Fast __getitem__ (no augmentation on val/test)
  - Optional per-sample stem return (for paired statistical tests)

Usage:
  from dataset import get_dataloaders
  loaders = get_dataloaders(cfg, model_type="swin")                    # (image, label)
  loaders = get_dataloaders(cfg, model_type="swin", return_stem=True)  # (image, label, stem)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path


# ─────────────────────────────────────────────
# Augmentation pipelines
# ─────────────────────────────────────────────

def get_train_transforms(cfg: dict) -> A.Compose:
    """
    Training augmentation.
    Both image and mask receive identical spatial transforms.
    Only image receives photometric transforms.

    Elastic deformation is particularly valuable for MRI — it simulates
    realistic anatomical variation across patients.
    """
    aug = cfg["augmentation"]["train"]
    img_size = cfg["dataset"]["image_size"]

    transforms = []

    # Spatial transforms (applied to image AND edge label identically)
    if aug.get("horizontal_flip"):
        transforms.append(A.HorizontalFlip(p=0.5))
    if aug.get("vertical_flip"):
        transforms.append(A.VerticalFlip(p=0.5))
    if aug.get("rotation_limit"):
        transforms.append(A.Rotate(
            limit=aug["rotation_limit"],
            border_mode=0,  # constant padding (black) — safe for MRI
            p=0.7
        ))
    if aug.get("elastic_prob", 0) > 0:
        transforms.append(A.ElasticTransform(
            alpha=120, sigma=120 * 0.05,
            p=aug["elastic_prob"]
        ))

    # Photometric transforms (image only — edge labels are binary, not affected)
    if aug.get("brightness_limit"):
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=aug["brightness_limit"],
            contrast_limit=aug["contrast_limit"],
            p=0.5
        ))
    if aug.get("noise_prob", 0) > 0:
        transforms.append(A.GaussNoise(
            std_range=(0.02, 0.10),
            p=aug["noise_prob"]
        ))

    # Final: ensure size is correct, convert to tensor
    transforms += [
        A.Resize(img_size, img_size),
        ToTensorV2(),
    ]

    return A.Compose(transforms)


def get_val_transforms(cfg: dict) -> A.Compose:
    """Validation/test: resize only, no augmentation."""
    img_size = cfg["dataset"]["image_size"]
    return A.Compose([
        A.Resize(img_size, img_size),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class MRIEdgeDataset(Dataset):
    """
    Loads preprocessed MRI images and binary edge labels from .npy files.

    Args:
        stems:         List of file stems (from train.txt / val.txt / test.txt)
        proc_dir:      Directory containing image .npy files
        edge_dir:      Directory containing edge label .npy files
        transform:     Albumentations transform pipeline
        three_channel: If True, replicate grayscale → (3, H, W) for pretrained models
        return_stem:   If True, __getitem__ also returns the sample's stem string.
                       Default False keeps the original 2-tuple (image, label) so
                       existing training/evaluation scripts are unaffected. Set True
                       only for paired statistical tests that must align samples by
                       identity (e.g. the Wilcoxon signed-rank test).
    """

    def __init__(self,
                 stems: list,
                 proc_dir: str,
                 edge_dir: str,
                 transform=None,
                 three_channel: bool = False,
                 return_stem: bool = False):

        self.stems         = stems
        self.proc_dir      = Path(proc_dir)
        self.edge_dir      = Path(edge_dir)
        self.transform     = transform
        self.three_channel = three_channel
        self.return_stem   = return_stem

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]

        # Load float32 arrays
        image = np.load(self.proc_dir / f"{stem}.npy")   # (H, W) float32 [0,1]
        label = np.load(self.edge_dir / f"{stem}.npy")   # (H, W) float32 {0,1}

        # Albumentations expects uint8 HWC for spatial transforms
        # We work in float32 and pass as-is (ToTensorV2 handles the rest)
        image_u8 = (image * 255).astype(np.uint8)
        label_u8 = (label * 255).astype(np.uint8)

        if self.transform:
            augmented = self.transform(image=image_u8, mask=label_u8)
            image_t = augmented["image"].float() / 255.0   # (1, H, W) or (H, W)
            label_t = augmented["mask"].float() / 255.0    # (H, W)
        else:
            image_t = torch.from_numpy(image).unsqueeze(0)  # (1, H, W)
            label_t = torch.from_numpy(label)               # (H, W)

        # Ensure image is (1, H, W) after ToTensorV2
        if image_t.dim() == 2:
            image_t = image_t.unsqueeze(0)

        # Replicate to 3 channels for pretrained ViT/Swin
        if self.three_channel:
            image_t = image_t.repeat(3, 1, 1)  # (3, H, W)

        # Label: (1, H, W) — needed for BCE loss
        label_t = label_t.unsqueeze(0) if label_t.dim() == 2 else label_t

        # Binarize label (augmentation may introduce intermediate values)
        label_t = (label_t > 0.5).float()

        # Conditional return — keeps existing 2-tuple callers working unchanged
        if self.return_stem:
            return image_t, label_t, stem
        return image_t, label_t


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────

def load_stems(split_file: str) -> list:
    """Load list of file stems from a split .txt file."""
    path = Path(split_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_file}\n"
            f"Run preprocessing.py first to generate train/val/test splits."
        )
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def get_dataloaders(cfg: dict,
                    model_type: str = "swin",
                    return_stem: bool = False) -> dict:
    """
    Build train / val / test DataLoaders.

    Args:
        cfg:         Full config dict
        model_type:  "unet" | "swin" | "hybrid" | "vit"
                     Determines whether 3-channel replication is applied.
        return_stem: If True, datasets yield (image, label, stem) per sample.
                     Default False preserves the original (image, label) tuple,
                     so train.py, train_dbat.py, evaluate.py, and the McNemar
                     scripts continue to work without modification.

    Returns:
        dict with keys "train", "val", "test"
    """
    # Models that require 3-channel input (pretrained on ImageNet)
    three_ch_models = {"swin", "vit", "hybrid"}
    three_channel = model_type.lower() in three_ch_models

    proc_dir = cfg["paths"]["processed_data"]
    edge_dir = cfg["paths"]["edge_maps"]

    # Load split stems
    train_stems = load_stems(str(Path(proc_dir) / "train.txt"))
    val_stems   = load_stems(str(Path(proc_dir) / "val.txt"))
    test_stems  = load_stems(str(Path(proc_dir) / "test.txt"))

    print(f"\nDataLoader — model: {model_type} | 3-channel: {three_channel} "
          f"| return_stem: {return_stem}")
    print(f"  Train: {len(train_stems)} | Val: {len(val_stems)} | Test: {len(test_stems)}")

    # Transforms
    train_tf = get_train_transforms(cfg)
    val_tf   = get_val_transforms(cfg)

    # Datasets
    train_ds = MRIEdgeDataset(train_stems, proc_dir, edge_dir,
                               transform=train_tf, three_channel=three_channel,
                               return_stem=return_stem)
    val_ds   = MRIEdgeDataset(val_stems,   proc_dir, edge_dir,
                               transform=val_tf,   three_channel=three_channel,
                               return_stem=return_stem)
    test_ds  = MRIEdgeDataset(test_stems,  proc_dir, edge_dir,
                               transform=val_tf,   three_channel=three_channel,
                               return_stem=return_stem)

    loader_kwargs = dict(
        batch_size  = cfg["training"]["batch_size"],
        num_workers = cfg["dataset"]["num_workers"],
        pin_memory  = cfg["dataset"]["pin_memory"],
    )

    loaders = {
        "train": DataLoader(train_ds, shuffle=True,  **loader_kwargs),
        "val":   DataLoader(val_ds,   shuffle=False, **loader_kwargs),
        "test":  DataLoader(test_ds,  shuffle=False, **loader_kwargs),
    }

    return loaders


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import yaml

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    # Default path: 2-tuple (image, label)
    for model in ["unet", "swin"]:
        loaders = get_dataloaders(cfg, model_type=model)
        imgs, labels = next(iter(loaders["train"]))
        print(f"\n[{model}] (2-tuple)")
        print(f"  Image batch:  {imgs.shape}   dtype={imgs.dtype}  "
              f"min={imgs.min():.3f}  max={imgs.max():.3f}")
        print(f"  Label batch:  {labels.shape}  dtype={labels.dtype}  "
              f"unique={labels.unique().tolist()}")

    # Opt-in path: 3-tuple (image, label, stem)
    loaders = get_dataloaders(cfg, model_type="swin", return_stem=True)
    imgs, labels, stems = next(iter(loaders["test"]))
    print(f"\n[swin] (3-tuple, return_stem=True)")
    print(f"  Image batch:  {imgs.shape}")
    print(f"  Stems sample: {list(stems)[:3]}")