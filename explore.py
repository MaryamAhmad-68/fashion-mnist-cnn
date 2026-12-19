"""Step 1: look at the data, splits and tensor shapes (for the 'Data and model' viva marks)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from common import *

os.makedirs("figures", exist_ok=True)
train_loader, val_loader, test_loader = get_loaders(batch_size=64)
print(f"Train: {len(train_loader.dataset)}  Val: {len(val_loader.dataset)}  Test: {len(test_loader.dataset)}")

x, y = next(iter(train_loader))
print("One batch  x:", tuple(x.shape), " y:", tuple(y.shape))
print("\nShape after each layer (batch of 64):")
trace_shapes(CNN(), x)
print("\nParameters:", sum(p.numel() for p in CNN().parameters()))

full = FashionDataset(train=True)
counts = torch.bincount(full.y)
print("\nImages per class:", dict(zip(CLASSES, counts.tolist())))

fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for c, ax in enumerate(axes.flat):
    idx = (full.y == c).nonzero()[0].item()
    ax.imshow(full.x[idx, 0] * STD + MEAN, cmap="gray")
    ax.set_title(CLASSES[c]); ax.axis("off")
plt.tight_layout()
plt.savefig("figures/samples.png", dpi=150)
print("\nSaved figures/samples.png")