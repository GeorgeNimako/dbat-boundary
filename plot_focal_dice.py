"""
plot_focal_dice.py
Conceptual visualization of the Focal Dice Loss.
L = 1 - DICE^(1/beta), for several beta values.
Pure math — no model, no GPU, no data needed. Cannot crash.

Run:  python plot_focal_dice.py
"""
import numpy as np
import matplotlib.pyplot as plt

dice = np.linspace(0, 1, 400)
betas = [1, 1.5, 2, 3, 4]
colors = ["#3b4cc0", "#5bc8d8", "#4caf50", "#e53935", "#8e24aa"]

fig, ax = plt.subplots(figsize=(6, 4))
for b, c in zip(betas, colors):
    loss = 1 - dice ** (1.0 / b)     # focal Dice: power 1/beta on Dice
    ax.plot(dice, loss, color=c, linewidth=1.6, label=fr"$\beta$ = {b}")

ax.set_xlabel("DICE", fontsize=11)
ax.set_ylabel("loss", fontsize=11)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(fontsize=9, frameon=True)
ax.grid(True, linestyle="--", alpha=0.25)
plt.tight_layout()
import os; os.makedirs("results", exist_ok=True)
plt.savefig("results/focal_dice_loss_viz.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved -> results/focal_dice_loss_viz.png")
