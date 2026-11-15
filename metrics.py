"""
metrics.py
----------
Loss functions and evaluation metrics for MRI edge detection.

Losses:
  - CombinedLoss: weighted BCE + Dice (primary training loss)
  - DiceLoss:     standalone (for ablation)
  - BCELoss:      standalone with pos_weight (for ablation)

Metrics:
  - precision, recall, f1, iou, dice
  - MetricTracker: accumulates per-batch, computes epoch-level stats

All metrics operate on float32 tensors with sigmoid already applied,
thresholded to binary predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


# ─────────────────────────────────────────────
# Loss functions
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation/edge detection.

    Works directly on sigmoid probabilities (no thresholding during training).
    smooth=1.0 prevents division by zero on empty edge maps.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs   = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / \
               (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Weighted BCE + Dice Loss.

    BCE handles pixel-level precision; Dice handles region overlap.
    Together they address class imbalance better than either alone.

    Args:
        bce_weight:     Weight for BCE component (default 0.5)
        dice_weight:    Weight for Dice component (default 0.5)
        bce_pos_weight: Upweight positive (edge) class to counter imbalance.
                        Set to imbalance_ratio from EDA stats.
    """
    def __init__(self,
                 bce_weight: float = 0.5,
                 dice_weight: float = 0.5,
                 bce_pos_weight: float = 1.0):
        super().__init__()
        self.bce_weight  = bce_weight
        self.dice_weight = dice_weight
        self.dice_loss   = DiceLoss()

        pos_weight = torch.tensor([bce_pos_weight])
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce  = self.bce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice


def build_loss(cfg: dict) -> nn.Module:
    """Instantiate loss from config. Used in training loop."""
    loss_cfg = cfg["training"]["loss"]
    return CombinedLoss(
        bce_weight     = loss_cfg["bce_weight"],
        dice_weight    = loss_cfg["dice_weight"],
        bce_pos_weight = loss_cfg["bce_pos_weight"],
    )


# ─────────────────────────────────────────────
# Metric computation
# ─────────────────────────────────────────────

def compute_metrics(logits: torch.Tensor,
                    targets: torch.Tensor,
                    threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute precision, recall, F1, IoU, Dice for one batch.

    Args:
        logits:    Raw model output (before sigmoid), shape (B, 1, H, W)
        targets:   Binary ground truth, shape (B, 1, H, W)
        threshold: Sigmoid threshold for binary prediction

    Returns:
        Dict of metric name → float value
    """
    with torch.no_grad():
        preds = (torch.sigmoid(logits) > threshold).float()

        # Flatten for metric computation
        p = preds.view(-1)
        t = targets.view(-1)

        tp = (p * t).sum().item()
        fp = (p * (1 - t)).sum().item()
        fn = ((1 - p) * t).sum().item()

        smooth = 1e-6

        precision = tp / (tp + fp + smooth)
        recall    = tp / (tp + fn + smooth)
        f1        = 2 * precision * recall / (precision + recall + smooth)
        iou       = tp / (tp + fp + fn + smooth)
        dice      = (2 * tp) / (2 * tp + fp + fn + smooth)

    return {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "iou":       iou,
        "dice":      dice,
    }


# ─────────────────────────────────────────────
# Metric tracker (accumulates over epoch)
# ─────────────────────────────────────────────

class MetricTracker:
    """
    Accumulates per-batch metrics and computes epoch-level averages.

    Usage:
        tracker = MetricTracker()
        for batch in loader:
            ...
            metrics = compute_metrics(logits, labels)
            tracker.update(metrics, loss=loss.item())

        epoch_stats = tracker.summary()
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._sums   = {}
        self._counts = {}
        self._loss_sum   = 0.0
        self._loss_count = 0

    def update(self, metrics: dict, loss: float = None, n: int = 1):
        for k, v in metrics.items():
            self._sums[k]   = self._sums.get(k, 0.0) + v * n
            self._counts[k] = self._counts.get(k, 0) + n
        if loss is not None:
            self._loss_sum   += loss * n
            self._loss_count += n

    def summary(self) -> dict:
        result = {k: self._sums[k] / self._counts[k]
                  for k in self._sums}
        if self._loss_count > 0:
            result["loss"] = self._loss_sum / self._loss_count
        return result

    def __str__(self) -> str:
        s = self.summary()
        parts = []
        if "loss" in s:
            parts.append(f"loss={s['loss']:.4f}")
        for k in ["f1", "iou", "dice", "precision", "recall"]:
            if k in s:
                parts.append(f"{k}={s[k]:.4f}")
        return "  ".join(parts)
