import torch
from bwfd_loss import BoundaryConnectivityLoss

logits = torch.randn(2, 1, 64, 64, requires_grad=True)
targets = torch.zeros(2, 1, 64, 64)
targets[:, :, 20:25, 10:50] = 1.0

loss = BoundaryConnectivityLoss()(logits, targets)
loss.backward()
print("boundary-only grad nonzero:", logits.grad.abs().sum().item() > 0)