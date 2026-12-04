"""CNN2 classifier for one-sided bearing-vibration amplitude spectra."""

import math

import torch
from torch import nn


class CNN2(nn.Module):
    """Two Conv-BN-ReLU-pool blocks followed by a linear classifier.

    A 2048-point waveform produces a 1024-point spectrum and 3968 flattened
    features. The feature width follows the specified waveform length.
    """

    def __init__(self, num_classes: int, segment_length: int = 2048):
        super().__init__()
        self.num_classes = int(num_classes)
        self.segment_length = int(segment_length)
        if self.segment_length < 2 or self.segment_length % 2:
            raise ValueError("segment_length must be positive and even.")

        spectrum_length = self.segment_length // 2
        output_length = ((spectrum_length - 15) // 4 - 4) // 4
        if output_length < 1:
            raise ValueError("CNN2 requires at least 47 spectrum points.")
        self.feature_dim = 64 * output_length

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=16, stride=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4, stride=4),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4, stride=4),
            nn.Flatten(),
        )
        # Preserve the original CNN2 convolution and batch-norm initialization.
        for layer in self.features:
            if isinstance(layer, nn.Conv1d):
                std = math.sqrt(2.0 / (layer.kernel_size[0] * layer.out_channels))
                nn.init.normal_(layer.weight, 0.0, std)
            elif isinstance(layer, nn.BatchNorm1d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
