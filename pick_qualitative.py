# pick_qualitative.py — find the most illustrative slices for Fig 4.1
import yaml, torch
from dataset import get_dataloaders
from wilcoxon_test_corrected import get_per_image_iou_dl, load_baseline_model, load_dbat_model

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    device = "cuda"
    loaders = get_dataloaders(cfg, model_type="swin", return_stem=True)

    dbat = load_dbat_model(cfg, "bwfd", device)
    iou_dbat = get_per_image_iou_dl(dbat, loaders["test"], device, 0.5, 10)
    del dbat; torch.cuda.empty_cache()

    swin = load_baseline_model(cfg, "swin", device)
    iou_swin = get_per_image_iou_dl(swin, loaders["test"], device, 0.5, 10)

    shared = set(iou_dbat) & set(iou_swin)

    gaps = sorted(((iou_dbat[s] - iou_swin[s], s, iou_dbat[s], iou_swin[s]) for s in shared), reverse=True)
    print("\n=== Largest DBAT+BWFD advantage (best showcase panels) ===")
    for d, s, di, si in gaps[:8]:
        print(f"  {s:35s}  DBAT={di:.3f}  Swin={si:.3f}  gain=+{d:.3f}")

    both = sorted(((min(iou_dbat[s], iou_swin[s]), s, iou_dbat[s], iou_swin[s]) for s in shared), reverse=True)
    print("\n=== Both models strong (clean case) ===")
    for _, s, di, si in both[:3]:
        print(f"  {s:35s}  DBAT={di:.3f}  Swin={si:.3f}")

    hard = sorted((max(iou_dbat[s], iou_swin[s]), s, iou_dbat[s], iou_swin[s]) for s in shared)
    print("\n=== Failure case (both struggle — for limitations) ===")
    for _, s, di, si in hard[:3]:
        print(f"  {s:35s}  DBAT={di:.3f}  Swin={si:.3f}")

if __name__ == "__main__":
    main()