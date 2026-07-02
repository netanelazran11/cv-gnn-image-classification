"""
CNN models for CIFAR-10 image classification.

Implements three architectures from scratch:
  - BasicCNN: simple 3-block feature extractor
  - ResidualBlock / CIFAR_ResNet: ResNet-20 style (He et al., 2016)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBNReLU(nn.Sequential):
    """Conv2d → BatchNorm2d → ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1):
        padding = kernel // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Pre-activation residual block (identity or projection shortcut)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return out + self.shortcut(x)


# ---------------------------------------------------------------------------
# Model 1: BasicCNN
# ---------------------------------------------------------------------------

class BasicCNN(nn.Module):
    """
    Three convolutional stages followed by a global average pool and
    fully-connected head.  ~1.4M parameters.

    Args:
        num_classes: number of output classes (10 for CIFAR-10).
        dropout: dropout probability before the final linear layer.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            # stage 1: 32×32 → 32×32
            ConvBNReLU(3, 64),
            ConvBNReLU(64, 64),
            nn.MaxPool2d(2),          # 16×16
            nn.Dropout2d(0.1),

            # stage 2: 16×16 → 16×16
            ConvBNReLU(64, 128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(2),          # 8×8
            nn.Dropout2d(0.1),

            # stage 3: 8×8 → 8×8
            ConvBNReLU(128, 256),
            ConvBNReLU(256, 256),
            nn.AdaptiveAvgPool2d(1),  # 1×1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Model 2: CIFAR-ResNet  (ResNet-20 / 32 / 44 / 56 / 110)
# ---------------------------------------------------------------------------

class CIFAR_ResNet(nn.Module):
    """
    ResNet for CIFAR-10 following the original paper (He et al., 2016).

    Depth is controlled by `n`:  total layers = 6n + 2.
      n=3  → ResNet-20  (~0.27M params)
      n=5  → ResNet-32  (~0.46M params)
      n=9  → ResNet-56  (~0.85M params)

    Args:
        n: number of residual blocks per stage.
        num_classes: output dimension.
    """

    def __init__(self, n: int = 5, num_classes: int = 10):
        super().__init__()
        self.conv_in = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(16)

        self.stage1 = self._make_stage(16, 16, n, stride=1)
        self.stage2 = self._make_stage(16, 32, n, stride=2)
        self.stage3 = self._make_stage(32, 64, n, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, n: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_ch, out_ch, stride=stride)]
        for _ in range(n - 1):
            layers.append(ResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn_in(self.conv_in(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_cnn(name: str, **kwargs) -> nn.Module:
    """Return a CNN model by name.  name ∈ {'basic', 'resnet20', 'resnet32', 'resnet56'}."""
    if name == "basic":
        return BasicCNN(**kwargs)
    n_map = {"resnet20": 3, "resnet32": 5, "resnet56": 9}
    if name in n_map:
        return CIFAR_ResNet(n=n_map[name], **kwargs)
    raise ValueError(f"Unknown CNN: '{name}'. Choose from: basic, resnet20, resnet32, resnet56")
