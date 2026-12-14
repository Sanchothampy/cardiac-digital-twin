"""ResNet1D for single-lead ECG: (batch, 1, 2500) -> logits (batch, n_classes). Multi-label (sigmoid)."""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, k: int = 15, drop: float = 0.1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False)
        self.b1 = nn.GroupNorm(8, cout)  # GroupNorm (not BatchNorm) so federated averaging stays well behaved
        self.c2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False)
        self.b2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(drop)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.GroupNorm(8, cout))

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(self.drop(h)))
        return torch.relu(h + (x if self.skip is None else self.skip(x)))


class ResNet1D(nn.Module):
    def __init__(self, n_classes: int = 5, width: int = 32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(1, w, 15, 2, 7, bias=False), nn.GroupNorm(8, w), nn.ReLU())
        self.layers = nn.Sequential(
            Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1),
            Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1), Block(4 * w, 8 * w, 2),
        )
        self.head = nn.Linear(8 * w, n_classes)

    def features(self, x):
        return self.layers(self.stem(x))  # (batch, 8w, L/16): last conv maps, used by Grad-CAM

    def forward(self, x):
        f = self.features(x)
        return self.head(f.mean(-1))
