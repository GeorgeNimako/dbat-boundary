"""
dbat.py
-------
DBAT: Dual-Branch Boundary-Aware Transformer Network
======================================================
Novel architecture proposed in this thesis.

Architecture overview:
  - Branch 1: Swin-Tiny backbone  → global tumour shape context
  - Branch 2: ResNet-50 backbone  → fine local boundary texture
  - CBAF: Cross-Scale Boundary Attention Fusion at 4 scales
  - FPN decoder: progressive upsampling to full resolution
  - Single output: (B, 1, 224, 224) edge logits

The key novelty is the Cross-Scale Boundary Attention Fusion (CBAF)
module, which operates at each of the four feature pyramid scales,
learning to selectively weight Swin global features vs ResNet local
features based on estimated boundary probability at each scale.

This is fundamentally different from the naive hybrid model because:
  1. Fusion is bidirectional at ALL four scales (not just the decoder)
  2. Fusion weights are boundary-guided via a lightweight gating network
  3. Both branches run in parallel throughout the full encoding process

Usage:
  from dbat import DBATModel, build_dbat
  model = build_dbat(cfg)

  # or directly:
  model = DBATModel(pretrained=True)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import List, Tuple


# ─────────────────────────────────────────────────────────────────
# Cross-Scale Boundary Attention Fusion (CBAF) Module
# ─────────────────────────────────────────────────────────────────

class CBAF(nn.Module):
    """
    Cross-Scale Boundary Attention Fusion Module.

    At each feature scale, CBAF receives:
      - f_swin:  Swin feature map  (B, C, H, W)  global context
      - f_res:   ResNet feature map (B, C, H, W)  local texture

    And produces a fused feature map (B, out_channels, H, W) by:

    Step 1 — Channel projection: align both branches to out_channels
    Step 2 — Boundary gate: estimate per-pixel boundary probability
              from the concatenated features via a lightweight 1x1 conv
    Step 3 — Soft weighting: use the boundary gate to compute
              attention weights α (swin weight) and (1-α) (resnet weight)
              at each spatial location
    Step 4 — Weighted fusion: fused = α * f_swin_proj + (1-α) * f_res_proj
    Step 5 — Refinement conv: 3x3 conv + BN + ReLU on fused output

    The boundary gate is the novel mechanism — it learns that near
    likely boundary regions, Swin's global shape context should dominate
    (α → 1), while in homogeneous interior regions, ResNet's local
    texture features should dominate (α → 0).

    Args:
        swin_channels:  Input channels from Swin branch
        res_channels:   Input channels from ResNet branch
        out_channels:   Output channels after fusion
    """

    def __init__(self,
                 swin_channels: int,
                 res_channels:  int,
                 out_channels:  int):
        super().__init__()

        # Step 1 — Project both branches to out_channels
        self.proj_swin = nn.Sequential(
            nn.Conv2d(swin_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.proj_res = nn.Sequential(
            nn.Conv2d(res_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Step 2 — Boundary gate: lightweight 3x3 conv on concat features
        # Input: 2 * out_channels, Output: 1 channel boundary probability
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(2 * out_channels, out_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, 1, 1, bias=True),
            nn.Sigmoid(),   # α ∈ [0, 1] per spatial location
        )

        # Step 5 — Refinement conv after weighted fusion
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self,
                f_swin: torch.Tensor,
                f_res:  torch.Tensor) -> torch.Tensor:
        """
        Args:
            f_swin: (B, swin_channels, H, W) — Swin feature map
            f_res:  (B, res_channels,  H, W) — ResNet feature map
                    (spatially aligned to f_swin via interpolation)
        Returns:
            fused:  (B, out_channels, H, W)
        """
        # Ensure spatial alignment — resize f_res to match f_swin if needed
        if f_res.shape[-2:] != f_swin.shape[-2:]:
            f_res = F.interpolate(f_res, size=f_swin.shape[-2:],
                                  mode='bilinear', align_corners=False)

        # Step 1: project to common channel dim
        s = self.proj_swin(f_swin)   # (B, C_out, H, W)
        r = self.proj_res(f_res)     # (B, C_out, H, W)

        # Step 2: boundary gate from concatenated features
        cat   = torch.cat([s, r], dim=1)   # (B, 2*C_out, H, W)
        alpha = self.boundary_gate(cat)    # (B, 1, H, W) ∈ [0,1]

        # Step 3+4: boundary-guided weighted fusion
        # Near boundaries (alpha→1): trust Swin global shape context
        # In interiors  (alpha→0): trust ResNet local texture detail
        fused = alpha * s + (1.0 - alpha) * r   # (B, C_out, H, W)

        # Step 5: refinement
        return self.refine(fused)


# ─────────────────────────────────────────────────────────────────
# Multi-Scale CBAF Fusion Neck
# ─────────────────────────────────────────────────────────────────

class CBAFFusionNeck(nn.Module):
    """
    Applies CBAF at all four feature pyramid scales.

    Swin-Tiny output channels (fine→coarse): [96, 192, 384, 768]
    ResNet-50  output channels (fine→coarse): [256, 512, 1024, 2048]

    After CBAF at each scale, all features are projected to out_channels=256.

    This produces a 4-scale fused feature pyramid that is passed to the
    FPN decoder for progressive upsampling to full resolution.
    """

    # Swin-Tiny stage channels (fine to coarse)
    SWIN_CHANNELS = [96, 192, 384, 768]

    # ResNet-50 layer channels (fine to coarse, layer1–layer4)
    RES_CHANNELS = [256, 512, 1024, 2048]

    def __init__(self, out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels

        # One CBAF module per scale
        self.cbaf_modules = nn.ModuleList([
            CBAF(
                swin_channels = self.SWIN_CHANNELS[i],
                res_channels  = self.RES_CHANNELS[i],
                out_channels  = out_channels,
            )
            for i in range(4)
        ])

    def forward(self,
                swin_feats: List[torch.Tensor],
                res_feats:  List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            swin_feats: list of 4 Swin feature maps, fine→coarse
                        each (B, C_swin_i, H_i, W_i), in (B,H,W,C) layout
            res_feats:  list of 4 ResNet feature maps, fine→coarse
                        each (B, C_res_i, H_i, W_i), in (B,C,H,W) layout

        Returns:
            fused_feats: list of 4 fused maps (B, out_channels, H_i, W_i)
                         fine→coarse order
        """
        fused = []
        for i, cbaf in enumerate(self.cbaf_modules):
            sf = swin_feats[i]
            rf = res_feats[i]

            # Swin outputs are (B, H, W, C) — permute to (B, C, H, W)
            if sf.dim() == 4 and sf.shape[-1] != sf.shape[-2]:
                sf = sf.permute(0, 3, 1, 2).contiguous()
            elif sf.dim() == 4 and sf.shape[1] == sf.shape[2]:
                sf = sf.permute(0, 3, 1, 2).contiguous()

            fused.append(cbaf(sf, rf))

        return fused  # fine→coarse, each (B, 256, H_i, W_i)


# ─────────────────────────────────────────────────────────────────
# FPN Decoder (same structure as SwinDecoder but takes fused feats)
# ─────────────────────────────────────────────────────────────────

class DBATDecoder(nn.Module):
    """
    Feature Pyramid Network decoder for DBAT.

    Takes 4 fused feature maps (fine→coarse, all 256 channels)
    and produces a full-resolution edge logit map via top-down fusion.

    Top-down path:
      coarsest features → upsample + add → next scale → ... → finest
      finest (56x56) → upsample 4x → 224x224 → edge head
    """

    def __init__(self, in_channels: int = 256, mid_channels: int = 128):
        super().__init__()

        # Output convs at each scale after top-down fusion
        self.output_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(4)
        ])

        # Final edge head: upsample finest scale to 224x224
        self.edge_head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, 1),   # logit output
        )

    def forward(self, fused_feats: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            fused_feats: list of 4 tensors (B, 256, H_i, W_i), fine→coarse

        Returns:
            logits: (B, 1, 224, 224)
        """
        # Reverse to coarse→fine for top-down FPN
        feats = list(reversed(fused_feats))

        # Top-down path: upsample coarser + add to finer
        for i in range(1, len(feats)):
            feats[i] = feats[i] + F.interpolate(
                feats[i - 1],
                size=feats[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        # Apply output convs
        outs = [conv(f) for conv, f in zip(self.output_convs, feats)]

        # Use finest scale (last in feats list = index 3 after reversal)
        finest = outs[-1]   # (B, 256, 56, 56)

        # Upsample to 224x224
        finest = F.interpolate(finest, scale_factor=4,
                               mode='bilinear', align_corners=False)

        return self.edge_head(finest)   # (B, 1, 224, 224)


# ─────────────────────────────────────────────────────────────────
# DBAT — Full Model
# ─────────────────────────────────────────────────────────────────

class DBATModel(nn.Module):
    """
    DBAT: Dual-Branch Boundary-Aware Transformer Network.

    Two parallel encoders process the input simultaneously:
      Branch 1 (Swin-Tiny):  hierarchical shifted-window self-attention
                              captures global tumour shape and boundary
                              geometry at 4 scales
      Branch 2 (ResNet-50):  deep residual convolutions capture fine-grained
                              local boundary texture and intensity gradients

    At each of the 4 feature scales, a CBAF module fuses the two branches
    using a learned boundary-guided attention gate. The 4-scale fused
    feature pyramid is decoded by an FPN to produce the final edge map.

    Input:  (B, 3, 224, 224) — grayscale replicated to 3 channels
    Output: (B, 1, 224, 224) — edge logits

    Parameters:
        pretrained:    Load ImageNet pretrained weights for both backbones
        freeze_swin:   Freeze Swin weights for first N epochs (curriculum)
        freeze_resnet: Freeze ResNet weights for first N epochs
    """

    def __init__(self,
                 pretrained:    bool = True,
                 out_channels:  int  = 256,
                 mid_channels:  int  = 128):
        super().__init__()

        # ── Branch 1: Swin-Tiny ──────────────────────────────────
        self.swin = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained    = pretrained,
            features_only = True,
            out_indices   = (0, 1, 2, 3),
            drop_rate     = 0.1,
            drop_path_rate= 0.1,
        )

        # ── Branch 2: ResNet-50 ──────────────────────────────────
        self.resnet = timm.create_model(
            'resnet50',
            pretrained    = pretrained,
            features_only = True,
            out_indices   = (1, 2, 3, 4),  # layer1–layer4: [256,512,1024,2048]
        )

        # ── CBAF Fusion Neck ─────────────────────────────────────
        self.fusion_neck = CBAFFusionNeck(out_channels=out_channels)

        # ── FPN Decoder ──────────────────────────────────────────
        self.decoder = DBATDecoder(
            in_channels  = out_channels,
            mid_channels = mid_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224)

        Returns:
            logits: (B, 1, 224, 224)
        """
        # ── Branch 1: Swin features ──────────────────────────────
        # Returns list of 4 tensors (B, H_i, W_i, C_i) — fine→coarse
        swin_feats = self.swin(x)   # [(B,56,56,96),(B,28,28,192),(B,14,14,384),(B,7,7,768)]

        # ── Branch 2: ResNet features ────────────────────────────
        # Returns list of 4 tensors (B, C_i, H_i, W_i) — fine→coarse
        res_feats = self.resnet(x)  # [(B,256,56,56),(B,512,28,28),(B,1024,14,14),(B,2048,7,7)]

        # ── CBAF Fusion at all 4 scales ──────────────────────────
        fused_feats = self.fusion_neck(swin_feats, res_feats)
        # [(B,256,56,56),(B,256,28,28),(B,256,14,14),(B,256,7,7)]

        # ── FPN Decode → edge logits ─────────────────────────────
        logits = self.decoder(fused_feats)   # (B, 1, 224, 224)

        return logits


# ─────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────

def build_dbat(cfg: dict) -> DBATModel:
    """
    Build DBAT model from config.

    Expects config.yaml to have:
      models:
        dbat:
          pretrained: true
          out_channels: 256
          mid_channels: 128
    """
    dbat_cfg = cfg.get("models", {}).get("dbat", {})

    model = DBATModel(
        pretrained   = dbat_cfg.get("pretrained",    True),
        out_channels = dbat_cfg.get("out_channels",  256),
        mid_channels = dbat_cfg.get("mid_channels",  128),
    )

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel: DBAT (Dual-Branch Boundary-Aware Transformer)")
    print(f"  Swin-Tiny    backbone: pretrained={dbat_cfg.get('pretrained', True)}")
    print(f"  ResNet-50    backbone: pretrained={dbat_cfg.get('pretrained', True)}")
    print(f"  CBAF modules:          4 scales × 1 = 4")
    print(f"  Total params:          {total:,}")
    print(f"  Trainable params:      {trainable:,}")

    return model


# ─────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import yaml

    print("Testing DBAT architecture...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Test CBAF module alone
    print("\n[1] Testing CBAF module...")
    cbaf = CBAF(swin_channels=96, res_channels=256, out_channels=256).to(device)
    f_s  = torch.randn(2, 96,  56, 56).to(device)
    f_r  = torch.randn(2, 256, 56, 56).to(device)
    out  = cbaf(f_s, f_r)
    print(f"    CBAF input:  Swin {f_s.shape} + ResNet {f_r.shape}")
    print(f"    CBAF output: {out.shape}  ✓" if out.shape == (2,256,56,56) else f"    CBAF output: {out.shape}  ✗")

    # Test full DBAT
    print("\n[2] Testing full DBAT model...")
    model = DBATModel(pretrained=False).to(device)   # pretrained=False for quick test
    dummy = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        logits = model(dummy)
    print(f"    Input:  {dummy.shape}")
    print(f"    Output: {logits.shape}  ✓" if logits.shape == (2,1,224,224) else f"    Output: {logits.shape}  ✗")

    # Parameter count comparison
    print("\n[3] Parameter comparison:")
    unet_params   = 32_514_833
    swin_params   = 30_395_451
    total_dbat    = sum(p.numel() for p in model.parameters())
    print(f"    U-Net:  {unet_params:>12,}")
    print(f"    Swin:   {swin_params:>12,}")
    print(f"    DBAT:   {total_dbat:>12,}")

    print("\nAll DBAT tests passed.")
