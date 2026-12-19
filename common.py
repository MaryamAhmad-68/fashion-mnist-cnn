"""Shared code: data (Dataset + DataLoader + splits), CNN model, train/eval loops."""
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "fashion-mnist-cnn"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
MEAN, STD = 0.2860, 0.3530   # Fashion-MNIST training-set pixel mean / std
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess(x):
    """uint8 (N,28,28) or (28,28) -> normalised float (N,1,28,28)."""
    x = x.float() / 255.0
    x = (x - MEAN) / STD
    return x.unsqueeze(1) if x.ndim == 3 else x


class FashionDataset(Dataset):
    """Custom Dataset: __len__ says how many samples, __getitem__ returns one (image, label)."""

    def __init__(self, train, root="data"):
        base = datasets.FashionMNIST(root=root, train=train, download=True)
        self.x = preprocess(base.data)      # (N, 1, 28, 28)
        self.y = base.targets               # (N,)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def get_loaders(batch_size, n_val=6000):
    """60k official train images -> 54k train + 6k validation. 10k official test set stays untouched."""
    full = FashionDataset(train=True)
    train_ds, val_ds = random_split(
        full, [len(full) - n_val, n_val],
        generator=torch.Generator().manual_seed(SEED))
    test_ds = FashionDataset(train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader


class CNN(nn.Module):
    def __init__(self, c1=16, c2=32, fc=128, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # -> (c1,14,14)
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # -> (c2,7,7)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                       # -> c2*7*7
            nn.Linear(c2 * 7 * 7, fc), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc, 10),                  # raw logits (CrossEntropyLoss applies softmax itself)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def trace_shapes(model, x):
    """Print tensor shape after every layer (viva question 1)."""
    model.eval()
    with torch.no_grad():
        print(f"{'Input':<10} -> {tuple(x.shape)}")
        for layer in list(model.features) + list(model.classifier):
            x = layer(x)
            print(f"{layer.__class__.__name__:<10} -> {tuple(x.shape)}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()               # 1. clear old gradients
        out = model(x)                      # 2. forward pass
        loss = criterion(out, y)            # 3. compute loss
        loss.backward()                     # 4. backpropagation: compute gradients
        optimizer.step()                    # 5. update weights
        total_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def evaluate(model, loader, criterion, device):
    model.eval()                            # turns dropout off
    total_loss = correct = n = 0
    with torch.no_grad():                   # no gradient tracking: faster, less memory
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def predict_all(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu())
            labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()