"""Small classifier trained ONCE on real images, reused to judge all levels.

Protocol rule from the subject: a classifier trained a single time on the real
data set is used to score every generation level, so accuracy/comparisons across
levels are apples-to-apples. We use a compact LeNet-style net that fits a laptop.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoodleClassifier(nn.Module):
    """LeNet-ish net: 1->8->16 convs, then 2 dense layers -> C classes."""

    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28->14
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14->7
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def train_classifier(X: torch.Tensor, y: torch.Tensor, epochs: int = 12,
                     batch: int = 128, lr: float = 1e-3, val_split: float = 0.2):
    """Train a fresh classifier on real images; return (model, history).

    Train/val split is made ONCE with a fixed torch seed (`torch.manual_seed(42)`)
    before measurement so the evaluation set stays frozen.
    """
    torch.manual_seed(42)
    n = X.shape[0]
    n_val = int(n * val_split)
    perm = torch.randperm(n, device=X.device)
    X_train, y_train = X[perm[n_val:]], y[perm[n_val:]]
    X_val, y_val = X[perm[:n_val]], y[perm[:n_val]]

    model = DoodleClassifier(int(y.max().item()) + 1).to(X.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_acc": []}

    for ep in range(epochs):
        model.train()
        tl = 0.0
        for i in range(0, len(X_train), batch):
            xb, yb = X_train[i:i + batch], y_train[i:i + batch]
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            acc = (model(X_val).argmax(1) == y_val).float().mean().item()
        history["train_loss"].append(tl / len(X_train))
        history["val_acc"].append(acc)
    return model, history
