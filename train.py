"""
train.py
--------
Training loop for MRI edge detection thesis.

Features:
  - Unified training for U-Net, Swin, Hybrid models
  - Early stopping on validation IoU
  - Gradient clipping
  - Cosine LR scheduling
  - Checkpoint saving (best model + latest)
  - WandB experiment tracking
  - Per-epoch metric logging to CSV

Usage:
  python train.py --config config.yaml --model swin
  python train.py --config config.yaml --model unet
  python train.py --config config.yaml --model hybrid
  python train.py --config config.yaml --model swin --resume checkpoints/swin_best.pt
"""

import os
import csv
import yaml
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime

from dataset import get_dataloaders
from models  import build_model
from metrics import build_loss, compute_metrics, MetricTracker


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────

def set_seed(seed: int):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────
# Optimizer & scheduler
# ─────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    train_cfg = cfg["training"]
    return torch.optim.Adam(
        model.parameters(),
        lr           = train_cfg["learning_rate"],
        weight_decay = train_cfg["weight_decay"],
    )


def build_scheduler(optimizer, cfg: dict):
    sch_cfg = cfg["training"]["scheduler"]
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max   = sch_cfg["T_max"],
        eta_min = sch_cfg["eta_min"],
    )


# ─────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_score = None
        self.counter    = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        """Returns True if training should stop."""
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_score = score
            self.counter    = 0
        return self.should_stop


# ─────────────────────────────────────────────
# Train / validate one epoch
# ─────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device, cfg, scaler=None):
    model.train()
    tracker   = MetricTracker()
    grad_clip = cfg["training"]["grad_clip"]
    threshold = cfg["evaluation"]["threshold"]

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision (AMP) — halves VRAM usage, minimal accuracy impact
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        metrics = compute_metrics(logits, labels, threshold)
        tracker.update(metrics, loss=loss.item(), n=images.size(0))

    return tracker.summary()


@torch.no_grad()
def validate_epoch(model, loader, criterion, device, cfg):
    model.eval()
    tracker   = MetricTracker()
    threshold = cfg["evaluation"]["threshold"]

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits  = model(images)
        loss    = criterion(logits, labels)
        metrics = compute_metrics(logits, labels, threshold)
        tracker.update(metrics, loss=loss.item(), n=images.size(0))

    return tracker.summary()


# ─────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler and "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    return ckpt.get("epoch", 0), ckpt.get("best_val_iou", 0.0)


# ─────────────────────────────────────────────
# CSV logger
# ─────────────────────────────────────────────

class CSVLogger:
    def __init__(self, path: str):
        self.path    = path
        self.headers = None
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, epoch: int, train_stats: dict, val_stats: dict, lr: float):
        row = {"epoch": epoch, "lr": lr}
        row.update({f"train_{k}": v for k, v in train_stats.items()})
        row.update({f"val_{k}":   v for k, v in val_stats.items()})

        if self.headers is None:
            self.headers = list(row.keys())
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.headers).writeheader()

        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.headers).writerow(row)


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def train(cfg: dict, model_type: str, resume: str = None):
    # Setup
    set_seed(cfg["project"]["seed"])
    device = torch.device(cfg["project"]["device"] if torch.cuda.is_available()
                          else "cpu")
    print(f"\nTraining: {model_type.upper()}  |  Device: {device}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # Paths
    ckpt_dir  = Path(cfg["paths"]["checkpoints"])
    log_dir   = Path(cfg["paths"]["logs"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt   = str(ckpt_dir / f"{model_type}_best.pt")
    latest_ckpt = str(ckpt_dir / f"{model_type}_latest.pt")
    csv_log     = str(log_dir  / f"{model_type}_training.csv")

    # Components
    loaders   = get_dataloaders(cfg, model_type=model_type)
    model     = build_model(cfg, model_type).to(device)
    criterion = build_loss(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    es_cfg    = cfg["training"]["early_stopping"]
    stopper   = EarlyStopping(patience=es_cfg["patience"],
                               min_delta=es_cfg["min_delta"])
    logger    = CSVLogger(csv_log)

    # AMP scaler (mixed precision) — safe to use on any CUDA GPU
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # Resume from checkpoint
    start_epoch    = 0
    best_val_iou   = 0.0
    if resume and Path(resume).exists():
        print(f"Resuming from: {resume}")
        start_epoch, best_val_iou = load_checkpoint(
            resume, model, optimizer, scheduler
        )
        print(f"  Resumed at epoch {start_epoch}, best IoU={best_val_iou:.4f}\n")

    # WandB
    use_wandb = cfg["wandb"]["enabled"]
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project = cfg["wandb"]["project"],
                entity  = cfg["wandb"]["entity"] or None,
                name    = f"{model_type}_{datetime.now().strftime('%m%d_%H%M')}",
                config  = {
                    "model":    model_type,
                    "lr":       cfg["training"]["learning_rate"],
                    "batch":    cfg["training"]["batch_size"],
                    "epochs":   cfg["training"]["epochs"],
                    "loss_bce": cfg["training"]["loss"]["bce_weight"],
                    "loss_dice":cfg["training"]["loss"]["dice_weight"],
                }
            )
        except ImportError:
            print("[warn] wandb not installed — logging to CSV only.")
            use_wandb = False

    # Training loop
    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train F1':>9}  "
          f"{'Val Loss':>9}  {'Val IoU':>8}  {'Val F1':>8}  {'LR':>10}")
    print("-" * 72)

    epochs = cfg["training"]["epochs"]

    for epoch in range(start_epoch + 1, epochs + 1):
        train_stats = train_epoch(model, loaders["train"], criterion,
                                   optimizer, device, cfg, scaler)
        val_stats   = validate_epoch(model, loaders["val"], criterion,
                                      device, cfg)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # Log
        logger.log(epoch, train_stats, val_stats, current_lr)

        if use_wandb:
            import wandb
            wandb.log({
                "epoch": epoch, "lr": current_lr,
                **{f"train/{k}": v for k, v in train_stats.items()},
                **{f"val/{k}":   v for k, v in val_stats.items()},
            })

        # Print row
        print(f"{epoch:>6}  "
              f"{train_stats['loss']:>10.4f}  "
              f"{train_stats.get('f1', 0):>9.4f}  "
              f"{val_stats['loss']:>9.4f}  "
              f"{val_stats.get('iou', 0):>8.4f}  "
              f"{val_stats.get('f1', 0):>8.4f}  "
              f"{current_lr:>10.2e}")

        # Save best checkpoint
        val_iou = val_stats.get("iou", 0.0)
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            save_checkpoint({
                "epoch":          epoch,
                "model_type":     model_type,
                "model_state":    model.state_dict(),
                "optimizer_state":optimizer.state_dict(),
                "scheduler_state":scheduler.state_dict(),
                "best_val_iou":   best_val_iou,
                "val_stats":      val_stats,
                "train_stats":    train_stats,
                "cfg":            cfg,
            }, best_ckpt)
            print(f"         ↑ New best val IoU: {best_val_iou:.4f} → {best_ckpt}")

        # Save latest checkpoint (for resuming)
        save_checkpoint({
            "epoch":          epoch,
            "model_state":    model.state_dict(),
            "optimizer_state":optimizer.state_dict(),
            "scheduler_state":scheduler.state_dict(),
            "best_val_iou":   best_val_iou,
            "cfg":            cfg,
        }, latest_ckpt)

        # Early stopping
        if stopper.step(val_iou):
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(no improvement for {es_cfg['patience']} epochs)\n")
            break

    print(f"\n{'='*55}")
    print(f"  Training complete: {model_type.upper()}")
    print(f"  Best val IoU: {best_val_iou:.4f}")
    print(f"  Best model  : {best_ckpt}")
    print(f"  Training log: {csv_log}")
    print(f"{'='*55}")
    print(f"\nNext: python evaluate.py --config config.yaml --model {model_type}")

    if use_wandb:
        import wandb
        wandb.finish()

    return best_val_iou


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MRI Edge Detection Model")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model",  type=str, default="swin",
                        choices=["unet", "swin", "hybrid"],
                        help="Model architecture to train")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg, args.model, resume=args.resume)
