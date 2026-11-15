"""
plot_iou_bars.py
Horizontal bar chart of test-set IoU for all eight models.
Uses the verified aggregate test IoU values from the benchmark.
Pure plotting — no model, no GPU. Cannot crash.
Run:  python plot_iou_bars.py
"""
import numpy as np
import matplotlib.pyplot as plt

# Verified test-set aggregate IoU
models = ["Canny","Sobel","Laplacian","Hybrid","U-Net","Swin-Tiny",
          "DBAT + BCE+Dice","DBAT + BWFD (proposed)"]
iou    = [0.0106, 0.0045, 0.0064, 0.2092, 0.2270, 0.2193, 0.2299, 0.2216]
groups = ["classical","classical","classical","deep","deep","deep","dbat","dbat"]
cmap = {"classical":"#9e9e9e","deep":"#4a90c0","dbat":"#b22222"}
colors = [cmap[g] for g in groups]

order = np.argsort(iou)                 # ascending, best at top after invert
models = [models[i] for i in order]
iou    = [iou[i]    for i in order]
colors = [colors[i] for i in order]

fig, ax = plt.subplots(figsize=(8.5, 5))
ypos = np.arange(len(models))
bars = ax.barh(ypos, iou, color=colors, edgecolor="white", height=0.7)
ax.set_yticks(ypos); ax.set_yticklabels(models, fontsize=10)
ax.set_xlabel("Test-set IoU", fontsize=11)
ax.set_xlim(0, 0.30)
ax.set_title("Boundary-detection IoU across all eight models (TCGA test set)", fontsize=11.5)
ax.grid(axis="x", linestyle="--", alpha=0.3)

# value labels
for b, v in zip(bars, iou):
    ax.text(v + 0.006, b.get_y()+b.get_height()/2, f"{v:.4f}",
            va="center", ha="left", fontsize=9)

# legend
from matplotlib.patches import Patch
leg = [Patch(color="#9e9e9e", label="Classical operators"),
       Patch(color="#4a90c0", label="Deep baselines"),
       Patch(color="#b22222", label="DBAT (proposed)")]
ax.legend(handles=leg, loc="lower right", fontsize=9, frameon=True)

plt.tight_layout()
import os; os.makedirs("results", exist_ok=True)
plt.savefig("results/figure_iou_bars.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved -> results/figure_iou_bars.png")
