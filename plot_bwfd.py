"""
plot_bwfd.py
Conceptual visualisation of the three BWFD loss components, using the
ACTUAL formulas from bwfd_loss.py in this thesis:

  1. Focal term:  FL = -alpha * (1-p_t)^gamma * log(p_t)
     Plotted as loss vs predicted probability of the TRUE class (p_t),
     for several gamma values, showing how large gamma down-weights
     easy (well-classified, high p_t) pixels.

  2. Soft Dice term:  L_dice = 1 - Dice
     Plotted as loss vs Dice overlap (linear, monotone decreasing).

  3. Boundary connectivity term: L_bnd = MSE(dilate(pred)-pred,
     dilate(gt)-gt). Plotted schematically as loss vs the fraction of
     boundary-halo mismatch, illustrating that perfectly matched
     connectivity gives zero loss and increasing mismatch raises it.

Pure math / schematic — no model, no GPU, no data. Cannot crash.
Run:  python plot_bwfd.py
"""
import numpy as np
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# ---- 1. Focal term: effect of gamma ----
p = np.linspace(1e-3, 1, 400)          # p_t = prob of the true class
alpha = 0.25
for g, c in zip([0, 0.5, 1, 2, 5],
                ["#3b4cc0","#5bc8d8","#4caf50","#e53935","#8e24aa"]):
    fl = -alpha * (1 - p)**g * np.log(p)
    axes[0].plot(p, fl, color=c, linewidth=1.7,
                 label=fr"$\gamma$ = {g}" + (" (BCE·$\\alpha$)" if g==0 else ""))
axes[0].axvline(0.0, color="k", lw=0.5)
axes[0].set_title("(a) Focal term: down-weighting easy pixels", fontsize=11)
axes[0].set_xlabel(r"$p_t$  (predicted prob. of true class)", fontsize=10)
axes[0].set_ylabel("focal loss", fontsize=10)
axes[0].set_xlim(0,1); axes[0].set_ylim(0,3.0)
axes[0].legend(fontsize=8.5, frameon=True)
axes[0].grid(True, linestyle="--", alpha=0.25)
axes[0].annotate("easy, well-classified\npixels down-weighted",
                 xy=(0.85,0.05), xytext=(0.42,0.9), fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="gray"))

# ---- 2. Soft Dice term ----
dice = np.linspace(0,1,400)
axes[1].plot(dice, 1-dice, color="#4caf50", linewidth=2.0)
axes[1].set_title("(b) Soft Dice term: regional overlap", fontsize=11)
axes[1].set_xlabel("Dice overlap", fontsize=10)
axes[1].set_ylabel("Dice loss  (1 − Dice)", fontsize=10)
axes[1].set_xlim(0,1); axes[1].set_ylim(0,1)
axes[1].grid(True, linestyle="--", alpha=0.25)

# ---- 3. Connectivity term (schematic) ----
mism = np.linspace(0,1,400)            # fraction of boundary-halo mismatch
axes[2].plot(mism, mism**2, color="#e53935", linewidth=2.0)
axes[2].set_title("(c) Connectivity term: boundary-halo mismatch", fontsize=11)
axes[2].set_xlabel("boundary-halo mismatch (normalised)", fontsize=10)
axes[2].set_ylabel("connectivity loss (MSE)", fontsize=10)
axes[2].set_xlim(0,1); axes[2].set_ylim(0,1)
axes[2].grid(True, linestyle="--", alpha=0.25)
axes[2].annotate("perfectly connected\nprediction → 0 loss",
                 xy=(0.02,0.02), xytext=(0.28,0.55), fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="gray"))

plt.tight_layout()
import os; os.makedirs("results", exist_ok=True)
plt.savefig("results/figure_3_x_bwfd_components.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved -> results/figure_3_x_bwfd_components.png")
