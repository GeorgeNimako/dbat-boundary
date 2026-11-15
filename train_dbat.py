import warnings
warnings.filterwarnings("ignore")

import os
import csv
import yaml
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime

from dataset  import get_dataloaders
from metrics  import compute_metrics, MetricTracker
from dbat     import build_dbat
from bwfd_loss import build_bwfd_loss

# Also import old combined loss for ablation comparison
from metrics import build_loss as build_combined_loss



# Reproducibility
def set_seed(seed: int):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False



# Early stopping
class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience    = patience
        self.min_delta   = min_delta
        self.best_score  = None
        self.counter     = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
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



# CSV logger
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



# Checkpoint helpers
def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler and "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    return ckpt.get("epoch", 0), ckpt.get("best_val_iou", 0.0)



# Train / val one epoch
def train_epoch(model, loader, criterion, optimizer, device, cfg, scaler=None):
    model.train()
    tracker   = MetricTracker()
    grad_clip = cfg["training"]["grad_clip"]
    threshold = cfg["evaluation"]["threshold"]

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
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



# Main training function
def train_dbat(cfg: dict, loss_type: str = "bwfd", resume: str = None, tag: str = ""):
    """
    Train DBAT model.

    Args:
        cfg:       Full config dict
        loss_type: "bwfd" (novel) or "combined" (old BCE+Dice, for ablation)
        resume:    Path to checkpoint to resume from
    """
    set_seed(cfg["project"]["seed"])
    device = torch.device(cfg["project"]["device"]
                          if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Training: DBAT  |  Loss: {loss_type.upper()}")
    print(f"  Device:   {device}")
    print(f"  Time:     {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}\n")

    # Paths
    # Paths
    model_name = f"dbat_{loss_type}" + (f"_{tag}" if tag else "")
    ckpt_dir   = Path(cfg["paths"]["checkpoints"])
    log_dir    = Path(cfg["paths"]["logs"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt   = str(ckpt_dir / f"{model_name}_best.pt")
    latest_ckpt = str(ckpt_dir / f"{model_name}_latest.pt")
    csv_log     = str(log_dir  / f"{model_name}_training.csv")

    # DataLoaders — DBAT uses 3-channel input (same as swin)
    loaders = get_dataloaders(cfg, model_type="swin")

    # Model
    model = build_dbat(cfg).to(device)

    # Loss function
    if loss_type == "bwfd":
        criterion = build_bwfd_loss(cfg).to(device)
        print(f"  Using BWFD Loss (Focal + Dice + Boundary Connectivity)")
    elif loss_type == "focaldice":
        criterion = build_bwfd_loss(cfg).to(device)   # boundary_weight from config (0.0 / 0.1 / 0.05)
        print(f"  Using Focal + Dice (connectivity term OFF — ablation)")
    else:
        criterion = build_combined_loss(cfg).to(device)
        print(f"  Using Combined BCE+Dice Loss (ablation baseline)")
    
    
    # Optimiser + scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = cfg["training"]["learning_rate"],
        weight_decay = cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max   = cfg["training"]["scheduler"]["T_max"],
        eta_min = cfg["training"]["scheduler"]["eta_min"],
    )

    # AMP scaler
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    # Early stopping
    es_cfg  = cfg["training"]["early_stopping"]
    stopper = EarlyStopping(patience=es_cfg["patience"],
                            min_delta=es_cfg["min_delta"])
    logger  = CSVLogger(csv_log)

    # Resume
    start_epoch  = 0
    best_val_iou = 0.0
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
                name    = f"{model_name}_{datetime.now().strftime('%m%d_%H%M')}",
                config  = {
                    "model":      "DBAT",
                    "loss":       loss_type,
                    "lr":         cfg["training"]["learning_rate"],
                    "batch":      cfg["training"]["batch_size"],
                    "epochs":     cfg["training"]["epochs"],
                    "novel_cbaf": True,
                    "novel_bwfd": loss_type == "bwfd",
                }
            )
        except ImportError:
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

        logger.log(epoch, train_stats, val_stats, current_lr)

        if use_wandb:
            import wandb
            wandb.log({
                "epoch": epoch, "lr": current_lr,
                **{f"train/{k}": v for k, v in train_stats.items()},
                **{f"val/{k}":   v for k, v in val_stats.items()},
            })

        print(f"{epoch:>6}  "
              f"{train_stats['loss']:>10.4f}  "
              f"{train_stats.get('f1', 0):>9.4f}  "
              f"{val_stats['loss']:>9.4f}  "
              f"{val_stats.get('iou', 0):>8.4f}  "
              f"{val_stats.get('f1', 0):>8.4f}  "
              f"{current_lr:>10.2e}")

        val_iou = val_stats.get("iou", 0.0)
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            save_checkpoint({
                "epoch":           epoch,
                "model_type":      model_name,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_iou":    best_val_iou,
                "val_stats":       val_stats,
                "train_stats":     train_stats,
                "loss_type":       loss_type,
                "cfg":             cfg,
            }, best_ckpt)
            print(f"         ↑ New best val IoU: {best_val_iou:.4f} → {best_ckpt}")

        save_checkpoint({
            "epoch":           epoch,
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_iou":    best_val_iou,
            "cfg":             cfg,
        }, latest_ckpt)

        if stopper.step(val_iou):
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(no improvement for {es_cfg['patience']} epochs)\n")
            break

    print(f"\n{'='*60}")
    print(f"  Training complete: DBAT + {loss_type.upper()}")
    print(f"  Best val IoU:  {best_val_iou:.4f}")
    print(f"  Best model:    {best_ckpt}")
    print(f"  Training log:  {csv_log}")
    print(f"{'='*60}")
    print(f"\nNext steps:")
    print(f"  1. Evaluate:  python evaluate_dbat.py --config config.yaml")
    print(f"  2. Ablation:  python train_dbat.py --config config.yaml --loss combined")

    if use_wandb:
        import wandb
        wandb.finish()

    return best_val_iou



# Entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train DBAT with BWFD Loss — Novel Contribution"
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--loss",   type=str, default="bwfd",
                        choices=["bwfd", "combined", "focaldice"],
                        help="bwfd=full novel loss | combined=BCE+Dice | focaldice=BWFD minus connectivity")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--tag",    type=str, default="",
                        help="optional checkpoint/log suffix, e.g. conn01")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train_dbat(cfg, loss_type=args.loss, resume=args.resume, tag=args.tag)