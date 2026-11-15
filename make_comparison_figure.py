# make_comparison_figure.py — side-by-side Swin vs DBAT for Fig 4.1
import yaml, torch, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataset import get_val_transforms
from wilcoxon_test_corrected import load_baseline_model, load_dbat_model

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    device = "cuda"
    proc = Path(cfg["paths"]["processed_data"]); edge = Path(cfg["paths"]["edge_maps"])
    out = Path("results/qualitative_comparison"); out.mkdir(parents=True, exist_ok=True)
    tf = get_val_transforms(cfg)

    panels = [
        ("TCGA_DU_6408_19860521_22", "Case A"),
        ("TCGA_HT_7881_19981015_31", "Case B"),
        ("TCGA_DU_8162_19961029_14", "Case C"),
        ("TCGA_FG_A60K_20040224_45", "Case D (clean)"),
        ("TCGA_DU_5871_19941206_31", "Case E (failure)"),
    ]

    swin = load_baseline_model(cfg, "swin", device)
    dbat = load_dbat_model(cfg, "bwfd", device)

    def predict(model, img3):
        with torch.no_grad():
            return (torch.sigmoid(model(img3.to(device))) > 0.5).float().cpu().numpy()[0,0]

    def iou(pred, gt):
        p, g = pred.flatten()>0.5, gt.flatten()>0.5
        tp=(p&g).sum(); fp=(p&~g).sum(); fn=(~p&g).sum()
        return tp/(tp+fp+fn+1e-6)

    n = len(panels)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3*n))
    cols = ["Input MRI", "Ground Truth", "Swin-Tiny", "DBAT+BWFD (Ours)"]
    for ax, c in zip(axes[0], cols): ax.set_title(c, fontsize=12)

    for r,(stem,label) in enumerate(panels):
        img = np.load(proc/f"{stem}.npy"); gt = np.load(edge/f"{stem}.npy")
        aug = tf(image=(img*255).astype(np.uint8), mask=(gt*255).astype(np.uint8))
        img3 = aug["image"].float().unsqueeze(0)/255.0
        if img3.shape[1]==1: img3 = img3.repeat(1,3,1,1)
        gt_r = (aug["mask"].numpy()>127).astype(float)
        ps = predict(swin, img3); pd = predict(dbat, img3)
        axes[r,0].imshow(img, cmap="gray")
        axes[r,1].imshow(gt_r, cmap="hot")
        axes[r,2].imshow(ps, cmap="hot");  axes[r,2].set_xlabel(f"IoU={iou(ps,gt_r):.3f}")
        axes[r,3].imshow(pd, cmap="hot");  axes[r,3].set_xlabel(f"IoU={iou(pd,gt_r):.3f}")
        axes[r,0].set_ylabel(label, fontsize=11)
        for c in range(4):
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])

    plt.tight_layout()
    fp = out/"figure_4_1_comparison.png"
    plt.savefig(fp, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved -> {fp}")

if __name__ == "__main__":
    main()