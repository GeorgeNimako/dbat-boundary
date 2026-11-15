"""
models.py
---------
All model architectures for the MRI edge detection thesis.

  1. ClassicalDetectors  — Canny, Sobel, Laplacian (CPU, NumPy-based)
  2. UNetModel           — segmentation_models_pytorch U-Net with ResNet-50 encoder
  3. SwinEdgeDetector    — Swin-Tiny backbone + FPN-style decoder for edge detection
  4. HybridModel         — ResNet-50 encoder + lightweight transformer decoder

Usage:
  from models import build_model
  model = build_model(cfg, model_type="swin")
  model = build_model(cfg, model_type="unet")
  model = build_model(cfg, model_type="hybrid")
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import timm

# segmentation_models_pytorch for U-Net
try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False
    print("[warn] segmentation_models_pytorch not installed. U-Net will be unavailable.")
    print("       pip install segmentation-models-pytorch")


# ─────────────────────────────────────────────
# 1. Classical detectors (baseline)
# ─────────────────────────────────────────────

class ClassicalDetectors:
    """
    Numpy/OpenCV classical edge detectors.
    Not PyTorch modules — called directly in evaluation.

    Input:  numpy array (H, W) float32 [0,1]
    Output: numpy array (H, W) float32 [0,1] binary edge map
    """

    @staticmethod
    def canny(image: np.ndarray, low: int = 30, high: int = 100) -> np.ndarray:
        img_u8 = (image * 255).astype(np.uint8)
        edges  = cv2.Canny(img_u8, low, high)
        return (edges / 255.0).astype(np.float32)

    @staticmethod
    def sobel(image: np.ndarray) -> np.ndarray:
        img_u8 = (image * 255).astype(np.uint8)
        gx = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        # Normalize and threshold at 0.2 (tune as needed)
        mag = mag / (mag.max() + 1e-8)
        return (mag > 0.2).astype(np.float32)

    @staticmethod
    def laplacian(image: np.ndarray) -> np.ndarray:
        img_u8  = (image * 255).astype(np.uint8)
        lap     = cv2.Laplacian(img_u8, cv2.CV_64F)
        lap_abs = np.abs(lap)
        lap_norm = lap_abs / (lap_abs.max() + 1e-8)
        return (lap_norm > 0.1).astype(np.float32)


# ─────────────────────────────────────────────
# 2. U-Net (CNN baseline)
# ─────────────────────────────────────────────

class UNetModel(nn.Module):
    """
    U-Net with ImageNet-pretrained ResNet-50 encoder.
    Adapted for single-channel MRI input (in_channels=1).
    Output: logits (B, 1, H, W) — apply sigmoid externally.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        if not SMP_AVAILABLE:
            raise ImportError("segmentation_models_pytorch required for U-Net.")

        model_cfg = cfg["models"]["unet"]
        self.model = smp.Unet(
            encoder_name    = model_cfg["encoder"],
            encoder_weights = model_cfg["encoder_weights"],
            in_channels     = model_cfg["in_channels"],
            classes         = model_cfg["classes"],
            activation      = model_cfg["activation"],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ─────────────────────────────────────────────
# 3. Swin Transformer edge detector
# ─────────────────────────────────────────────

class SwinDecoder(nn.Module):
    """
    Lightweight FPN-style decoder for Swin backbone features.

    Takes multi-scale features from Swin's 4 stages and progressively
    upsamples + fuses them to produce a full-resolution edge map.

    Stage output channels (swin_tiny):
      stage 0: 96  @ H/4
      stage 1: 192 @ H/8
      stage 2: 384 @ H/16
      stage 3: 768 @ H/32
    """

    def __init__(self, in_channels=(96, 192, 384, 768), out_channels=256):
        super().__init__()

        # Lateral 1x1 convs to normalize channel dims
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1, bias=False)
            for c in in_channels
        ])

        # Output conv after fusion at each scale
        self.output_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for _ in in_channels
        ])

        # Final head: upsample to full resolution → binary edge map
        self.head = nn.Sequential(
            nn.Conv2d(out_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, features: list) -> torch.Tensor:
        """
        features: list of 4 tensors from Swin stages (fine → coarse).
        timm swin_tiny with features_only returns (B, H, W, C) tensors.
        We permute each to (B, C, H, W) then reverse for top-down FPN.

        Stage channel sizes for swin_tiny: [96, 192, 384, 768]
        After permute+reverse: [768, 384, 192, 96] (coarse→fine)
        lateral[0] expects 768, lateral[1] expects 384, etc.
        """
        # Permute all features from (B, H, W, C) → (B, C, H, W)
        # Detect format: if dim1 < dim3 it's likely (B, H, W, C) since H,W << C
        converted = []
        for f in features:
            # swin_tiny stage outputs: (B, 56,56,96), (B,28,28,192), etc.
            # i.e. shape[1] == shape[2] (square spatial) and shape[3] is channels
            if f.shape[1] == f.shape[2]:
                # Square spatial dims → (B, H, W, C), permute to (B, C, H, W)
                f = f.permute(0, 3, 1, 2).contiguous()
            # else already (B, C, H, W)
            converted.append(f)

        # features now ordered fine→coarse: C=[96,192,384,768]
        # Reverse to coarse→fine for top-down FPN: C=[768,384,192,96]
        features = list(reversed(converted))

        # lateral[i] in_channels must match: [768, 384, 192, 96]
        laterals = [lat(f) for lat, f in zip(self.lateral, features)]

        # Top-down path: upsample and add
        for i in range(1, len(laterals)):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i - 1],
                size=laterals[i].shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        # Output convs
        outs = [conv(lat) for conv, lat in zip(self.output_convs, laterals)]

        # Use finest scale (index -1, which was stage0) as primary feature
        finest = outs[-1]

        # Upsample to input resolution (224x224)
        out = F.interpolate(finest, scale_factor=4, mode="bilinear", align_corners=False)

        return self.head(out)  # (B, 1, H, W) logits


class SwinEdgeDetector(nn.Module):
    """
    Swin-Tiny backbone + FPN decoder for edge detection.

    Uses timm's feature extraction interface to get multi-scale features.
    Input:  (B, 3, 224, 224) — grayscale replicated to 3ch
    Output: (B, 1, 224, 224) logits
    """

    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg["models"]["swin"]

        # Load Swin backbone, extract intermediate features
        self.backbone = timm.create_model(
            model_cfg["backbone"],
            pretrained      = model_cfg["pretrained"],
            features_only   = True,         # returns list of feature maps
            out_indices     = (0, 1, 2, 3), # all 4 stages
            drop_rate       = model_cfg["drop_rate"],
            drop_path_rate  = model_cfg["drop_path_rate"],
        )

        # Get actual channel counts from backbone (returned fine→coarse)
        feature_info = self.backbone.feature_info.channels()
        # Reverse to coarse→fine to match the reversed feature order in SwinDecoder.forward
        feature_info_reversed = list(reversed(feature_info))
        self.decoder = SwinDecoder(in_channels=feature_info_reversed, out_channels=256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)           # list of 4 feature maps
        logits   = self.decoder(features)     # (B, 1, H, W)
        return logits


# ─────────────────────────────────────────────
# 4. Hybrid model: CNN encoder + transformer decoder
# ─────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    """Lightweight MHSA block for the transformer decoder."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim   = dim,
            num_heads   = num_heads,
            dropout     = dropout,
            batch_first = True,
        )
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D) — flattened spatial tokens
        residual = x
        x, _ = self.attn(x, x, x)
        return self.norm(residual + self.drop(x))


class TransformerDecoderBlock(nn.Module):
    """Single transformer block: MHSA → FFN → residual connections."""

    def __init__(self, dim: int, num_heads: int, ffn_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        ffn_dim   = dim * ffn_ratio
        self.ffn  = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        return self.norm(x + self.ffn(x))


class HybridModel(nn.Module):
    """
    Hybrid CNN encoder (ResNet-50 via timm) + Transformer decoder.

    Architecture:
      - ResNet-50 extracts spatial features: (B, 2048, H/32, W/32)
      - Project to transformer_dim
      - Flatten spatial dims → sequence of tokens
      - N transformer blocks (global self-attention over spatial tokens)
      - Reshape back to spatial + upsample to full resolution
      - Predict edge map

    This captures both local CNN features and global contextual relationships
    — the key thesis contribution over pure CNN or pure transformer.

    Input:  (B, 3, 224, 224)
    Output: (B, 1, 224, 224) logits
    """

    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg["models"]["hybrid"]

        dim     = model_cfg["transformer_dim"]
        heads   = model_cfg["transformer_heads"]
        layers  = model_cfg["transformer_layers"]

        # CNN encoder — ResNet-50, drop classification head
        self.encoder = timm.create_model(
            model_cfg["encoder"],
            pretrained    = (model_cfg["encoder_weights"] == "imagenet"),
            features_only = True,
            out_indices   = (3,),   # only last stage: (B, 2048, 7, 7) at 224px input
        )
        encoder_channels = self.encoder.feature_info.channels()[-1]  # 2048

        # Project CNN features to transformer dimension
        self.proj = nn.Sequential(
            nn.Conv2d(encoder_channels, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        # Positional encoding (learnable, dynamic size)
        # Actual size determined at forward time; initialise for 14x14=196 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, 256, dim) * 0.02)

        # Transformer blocks
        self.transformer = nn.Sequential(*[
            TransformerDecoderBlock(dim, heads, dropout=0.1)
            for _ in range(layers)
        ])

        # Decoder: reshape tokens → spatial → upsample → edge head
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 256, 4, stride=2, padding=1),  # 7→14
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 14→28
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 28→56
            nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 56→112
            nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),     # 112→224
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN encoder
        feats = self.encoder(x)[-1]    # (B, 2048, 7, 7)

        # Project
        feats = self.proj(feats)        # (B, dim, 7, 7)
        B, D, H, W = feats.shape

        # Flatten to tokens
        tokens = feats.flatten(2).permute(0, 2, 1)  # (B, N, dim)
        N = tokens.shape[1]
        if N > self.pos_embed.shape[1]:
            # Interpolate pos_embed if token count exceeds pre-allocated size
            pe = self.pos_embed.permute(0, 2, 1)  # (1, dim, M)
            pe = F.interpolate(pe, size=N, mode='linear', align_corners=False)
            pe = pe.permute(0, 2, 1)              # (1, N, dim)
        else:
            pe = self.pos_embed[:, :N]
        tokens = tokens + pe

        # Transformer
        tokens = self.transformer(tokens)            # (B, 49, dim)

        # Reshape back to spatial
        feats = tokens.permute(0, 2, 1).reshape(B, D, H, W)  # (B, dim, 7, 7)

        # Upsample to full resolution (interpolate to 224x224 regardless of encoder output size)
        logits = self.decoder(feats)    # (B, 1, H', W')
        if logits.shape[-1] != 224:
            logits = F.interpolate(logits, size=(224, 224), mode='bilinear', align_corners=False)

        return logits


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def build_model(cfg: dict, model_type: str) -> nn.Module:
    """
    Instantiate model from config.

    Args:
        cfg:        Full config dict
        model_type: "unet" | "swin" | "hybrid"

    Returns:
        nn.Module ready for training
    """
    model_type = model_type.lower()

    if model_type == "unet":
        model = UNetModel(cfg)
    elif model_type == "swin":
        model = SwinEdgeDetector(cfg)
    elif model_type == "hybrid":
        model = HybridModel(cfg)
    else:
        raise ValueError(f"Unknown model type: {model_type}. "
                         f"Choose from: unet, swin, hybrid")

    # Parameter count
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {model_type}")
    print(f"  Total params:     {total:,}")
    print(f"  Trainable params: {trainable:,}")

    return model


# ─────────────────────────────────────────────
# Quick architecture test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import yaml

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Test each model with dummy input
    for name, channels in [("unet", 1), ("swin", 3), ("hybrid", 3)]:
        try:
            model = build_model(cfg, name).to(device)
            dummy = torch.randn(2, channels, 224, 224).to(device)
            with torch.no_grad():
                out = model(dummy)
            print(f"  [{name}] Input: {dummy.shape} → Output: {out.shape}  ✓")
            del model, dummy, out
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")
