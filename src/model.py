"""CNN architecture for facial emotion recognition.

Architecture:
    4 convolutional blocks (each: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool)
    Channels:  32 → 64 → 128 → 256
    Spatial:   48 → 24 → 12 → 6 → 3

    Classifier head: Flatten → FC(512) → ReLU → Dropout(0.5) → FC(7)

Input:  [B, 1, 48, 48]  (grayscale, normalised to [-1, 1])
Output: [B, 7]          (raw logits, one per emotion class)
"""

import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two conv layers with BN + ReLU, then MaxPool to halve spatial size."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),

        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),

        nn.MaxPool2d(kernel_size=2, stride=2),   # spatial size ÷ 2
    )


class EmotionCNN(nn.Module):
    """Small CNN trained from scratch on FER-2013."""

    def __init__(self, num_classes: int = 7, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            _conv_block(1,   32),    # [1,48,48]  → [32,24,24]
            _conv_block(32,  64),    # [32,24,24] → [64,12,12]
            _conv_block(64,  128),   # [64,12,12] → [128,6,6]
            _conv_block(128, 256),   # [128,6,6]  → [256,3,3]
        )

        # After 4 MaxPools: 48 / 2^4 = 3  →  256 × 3 × 3 = 2304 features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
