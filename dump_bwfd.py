import re

f = r"C:\Users\kofyf\Documents\thesis_project\wandb\run-20260515_055026-ty26vbyh\files\config.yaml"
lines = open(f, encoding="utf-8").read().splitlines()

# print the novel_bwfd block and any loss-related lines with context
for i, ln in enumerate(lines):
    low = ln.lower()
    if any(t in low for t in ["novel_bwfd", "boundary", "focal", "dilation", "gamma", "alpha", "dice_weight", "lambda", "loss"]):
        # print this line plus the next 2 for nested values
        print(f"{i}: {ln}")