"""
bwfd_loss.py
------------
BWFD: Boundary-Weighted Focal Dice Loss
=======================================
Novel loss function proposed in this thesis.

Designed specifically for sparse medical edge detection where:
  - Class imbalance is severe (1:182 edge-to-background ratio)
  - Boundary connectivity matters clinically (broken edges are harmful)
  - Standard BCE+Dice leaves significant false negatives

Components:
  L_BWFD = L_focal + λ₁·L_dice + λ₂·L_boundary

  1. L_focal   — Focal loss: automatically down-weights easy background
                 pixels, forces model to focus on hard boundary pixels.
                 Superior to BCE+pos_weight for extreme class imbalance.

  2. L_dice    — Soft Dice loss: optimises regional overlap between
                 predicted and ground truth edge regions.

  3. L_boundary — Boundary connectivity loss (novel component):
                 penalises topological discontinuities in predicted edges.
                 Computed as the MSE between the morphological "dilation
                 residuals" of prediction and ground truth:
                   L_boundary = MSE(dilate(pred) - pred, dilate(gt) - gt)
                 The dilation residual represents the "neighbourhood halo"
                 around each edge — penalising this encourages the model
                 to produce spatially connected, clinically coherent
                 boundary predictions rather than scattered edge pixels.

Usage:
  from bwfd_loss import BWFDLoss, build_bwfd_loss

  criterion = BWFDLoss(gamma=2.0, alpha=0.25,
                       dice_weight=0.5, boundary_weight=0.3)
  loss = criterion(logits, targets)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────
# Component 1: Focal Loss
# ─────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Binary Focal Loss (Lin et al., 2017).

    FL(p) = -α·(1-p)^γ·log(p)  for positive class
           -(1-α)·p^γ·log(1-p) for negative class

    The modulating factor (1-p)^γ down-weights well-classified
    background pixels, concentrating the gradient signal on the
    hard-to-classify boundary pixels.

    Args:
        gamma: Focusing parameter (default 2.0). Higher = more focus
               on hard examples. γ=0 reduces to standard BCE.
        alpha: Class balancing weight for positive class (default 0.25).
               Compensates for class imbalance alongside focal weighting.
        reduction: 'mean' or 'sum'
    """

    def __init__(self,
                 gamma:     float = 2.0,
                 alpha:     float = 0.25,
                 reduction: str   = 'mean'):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(self,
                logits:  torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, 1, H, W) raw model output before sigmoid
            targets: (B, 1, H, W) binary ground truth {0, 1}
        """
        # Standard BCE loss per pixel (no reduction yet)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )

        # Sigmoid probabilities for modulating factor
        probs = torch.sigmoid(logits)

        # p_t: probability of the TRUE class at each pixel
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # α_t: class-specific weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Focal modulating factor
        focal_weight = alpha_t * (1.0 - p_t) ** self.gamma

        focal_loss = focal_weight * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ─────────────────────────────────────────────────────────────────
# Component 2: Soft Dice Loss
# ─────────────────────────────────────────────────────────────────

class SoftDiceLoss(nn.Module):
    """
    Soft Dice Loss operating on sigmoid probabilities.
    Identical to the DiceLoss in metrics.py but self-contained here.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self,
                logits:  torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.sigmoid(logits).view(-1)
        targets = targets.view(-1)
        inter   = (probs * targets).sum()
        dice    = (2.0 * inter + self.smooth) / \
                  (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


# ─────────────────────────────────────────────────────────────────
# Component 3: Boundary Connectivity Loss (Novel)
# ─────────────────────────────────────────────────────────────────

class BoundaryConnectivityLoss(nn.Module):
    """
    Boundary Connectivity Loss — the novel component of BWFD.

    Motivation:
      Pixel-level losses (BCE, Focal, Dice) treat each pixel independently
      and cannot penalise geometric discontinuities in predicted boundaries.
      A predicted edge map with many isolated edge pixels scores similarly
      to one with a smooth, connected boundary on pixel-level metrics —
      but the connected boundary is far more clinically meaningful.

    Mechanism:
      We use morphological dilation (approximated by max-pooling) to
      compute the "neighbourhood halo" around each edge pixel:

        dilation_residual = dilate(map) - map

      This residual encodes the local connectivity structure: it is non-zero
      only at pixels adjacent to an edge pixel. By penalising the MSE between
      the prediction's dilation residual and the ground truth's dilation
      residual, we encourage the model to produce edge maps with similar
      local connectivity patterns to the expert-annotated ground truth.

        L_boundary = MSE(dilate(pred) - pred, dilate(gt) - gt)

    Args:
        dilation_kernel: Size of the max-pooling kernel approximating
                         morphological dilation (default 3 = 1-pixel dilation)
    """

    def __init__(self, dilation_kernel: int = 3):
        super().__init__()
        self.dilation_kernel = dilation_kernel
        self.padding = dilation_kernel // 2

    def _dilate(self, x: torch.Tensor) -> torch.Tensor:
        """
        Approximate morphological dilation via max-pooling.
        Input x: (B, 1, H, W) float32 probability map [0,1]
        """
        return F.max_pool2d(
            x,
            kernel_size = self.dilation_kernel,
            stride      = 1,
            padding     = self.padding,
        )

    def forward(self,
                logits:  torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, 1, H, W) raw model output
            targets: (B, 1, H, W) binary ground truth {0, 1}
        """
        # Convert logits to soft probabilities
        pred = torch.sigmoid(logits)

        # Dilation residuals for prediction and ground truth
        pred_residual = self._dilate(pred)    - pred
        gt_residual   = self._dilate(targets) - targets

        # MSE between residuals — penalises connectivity mismatch
        return F.mse_loss(pred_residual, gt_residual)


# ─────────────────────────────────────────────────────────────────
# BWFD Loss — Full Combined Loss
# ─────────────────────────────────────────────────────────────────

class BWFDLoss(nn.Module):
    """
    Boundary-Weighted Focal Dice Loss (BWFD).

    L_BWFD = L_focal + λ₁·L_dice + λ₂·L_boundary

    Args:
        gamma:            Focal loss focusing parameter (default 2.0)
        alpha:            Focal loss class balance weight (default 0.25)
        dice_weight:      Weight for Dice component λ₁ (default 0.5)
        boundary_weight:  Weight for connectivity component λ₂ (default 0.3)
        dilation_kernel:  Kernel size for boundary dilation (default 3)

    Design rationale:
      - Focal replaces BCE+pos_weight: more principled handling of the
        1:182 imbalance — hard boundary pixels receive amplified gradients
        automatically, without requiring manual pos_weight tuning.
      - Dice ensures regional overlap is directly optimised alongside
        the pixel-level focal objective.
      - Boundary connectivity loss is the novel component, encouraging
        clinically coherent, spatially connected boundary predictions.
        Weight 0.3 is recommended — tune via ablation if needed.
    """

    def __init__(self,
                 gamma:           float = 2.0,
                 alpha:           float = 0.25,
                 dice_weight:     float = 0.5,
                 boundary_weight: float = 0.3,
                 dilation_kernel: int   = 3):
        super().__init__()
        self.dice_weight     = dice_weight
        self.boundary_weight = boundary_weight

        self.focal    = FocalLoss(gamma=gamma, alpha=alpha)
        self.dice     = SoftDiceLoss()
        self.boundary = BoundaryConnectivityLoss(dilation_kernel=dilation_kernel)

    def forward(self,
                logits:  torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, 1, H, W) raw model output before sigmoid
            targets: (B, 1, H, W) binary ground truth {0.0, 1.0}

        Returns:
            scalar loss tensor
        """
        l_focal    = self.focal(logits, targets)
        l_dice     = self.dice(logits, targets)
        l_boundary = self.boundary(logits, targets)

        total = l_focal + self.dice_weight * l_dice + \
                self.boundary_weight * l_boundary

        return total

    def component_losses(self,
                         logits:  torch.Tensor,
                         targets: torch.Tensor) -> dict:
        """
        Return individual loss components for logging/ablation analysis.
        Useful for WandB logging to understand loss dynamics.
        """
        with torch.no_grad():
            l_focal    = self.focal(logits, targets).item()
            l_dice     = self.dice(logits, targets).item()
            l_boundary = self.boundary(logits, targets).item()
            total      = l_focal + self.dice_weight * l_dice + \
                         self.boundary_weight * l_boundary

        return {
            "loss_focal":    l_focal,
            "loss_dice":     l_dice,
            "loss_boundary": l_boundary,
            "loss_total":    total,
        }


# ─────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────

def build_bwfd_loss(cfg: dict) -> BWFDLoss:
    """
    Build BWFDLoss from config.

    Expects config.yaml to have:
      training:
        loss:
          type: bwfd           # or "combined" for old BCE+Dice
          focal_gamma: 2.0
          focal_alpha: 0.25
          dice_weight: 0.5
          boundary_weight: 0.3
          dilation_kernel: 3
    """
    loss_cfg = cfg["training"]["loss"]
    return BWFDLoss(
        gamma           = loss_cfg.get("focal_gamma",      2.0),
        alpha           = loss_cfg.get("focal_alpha",      0.25),
        dice_weight     = loss_cfg.get("dice_weight",      0.5),
        boundary_weight = loss_cfg.get("boundary_weight",  0.3),
        dilation_kernel = loss_cfg.get("dilation_kernel",  3),
    )


# ─────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────

# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Testing BWFD Loss on {device}")

#     # Simulate batch
#     B, H, W = 4, 224, 224
#     logits  = torch.randn(B, 1, H, W).to(device)
#     targets = torch.zeros(B, 1, H, W).to(device)
#     # Add some edge pixels (sparse — simulates real data)
#     targets[:, :, 50:55, 50:150] = 1.0
#     targets[:, :, 100:105, 80:180] = 1.0

#     criterion = BWFDLoss(
#         gamma=2.0, alpha=0.25,
#         dice_weight=0.5, boundary_weight=0.3
#     )

#     # Forward pass
#     loss = criterion(logits, targets)
#     print(f"\nBWFD Loss value: {loss.item():.4f}")

#     # Component breakdown
#     components = criterion.component_losses(logits, targets)
#     print("\nComponent breakdown:")
#     for k, v in components.items():
#         print(f"  {k:<20}: {v:.4f}")

#     # Gradient check
#     loss.backward()
#     print(f"\nGradient check: logits.grad is not None = {logits.grad is not None}")
#     print("\nAll BWFD tests passed.")
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing BWFD Loss on {device}")

    # Simulate batch — requires_grad_() so backward() has a leaf to flow into
    B, H, W = 4, 224, 224
    logits  = torch.randn(B, 1, H, W, device=device).requires_grad_()
    targets = torch.zeros(B, 1, H, W, device=device)
    # Add some edge pixels (sparse — simulates real data)
    targets[:, :, 50:55, 50:150]   = 1.0
    targets[:, :, 100:105, 80:180] = 1.0

    criterion = BWFDLoss(
        gamma=2.0, alpha=0.25,
        dice_weight=0.5, boundary_weight=0.3
    )

    # Forward pass
    loss = criterion(logits, targets)
    print(f"\nBWFD Loss value: {loss.item():.4f}")

    # Component breakdown
    components = criterion.component_losses(logits, targets)
    print("\nComponent breakdown:")
    for k, v in components.items():
        print(f"  {k:<20}: {v:.4f}")

    # Gradient check — full loss
    loss.backward()
    full_grad_ok = logits.grad is not None and logits.grad.abs().sum() > 0
    print(f"\nGradient check (full BWFD): nonzero grad = {full_grad_ok}")

    # Gradient check — boundary term IN ISOLATION
    # Confirms the novel connectivity loss is differentiable on its own,
    # i.e. it trains the network rather than acting as a detached diagnostic.
    logits_b = torch.randn(B, 1, H, W, device=device).requires_grad_()
    l_boundary = BoundaryConnectivityLoss()(logits_b, targets)
    l_boundary.backward()
    boundary_grad_ok = logits_b.grad is not None and logits_b.grad.abs().sum() > 0
    print(f"Gradient check (boundary only): nonzero grad = {boundary_grad_ok}")

    assert full_grad_ok and boundary_grad_ok, "Gradient did not propagate!"
    print("\nAll BWFD tests passed.")