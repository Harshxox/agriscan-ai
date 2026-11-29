"""Custom CNN model used as the simple baseline in AgriScan AI."""

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class AgriScanCNN(nn.Module):
    """Custom 4-block baseline CNN with Global Average Pooling (Slide 6)."""

    def __init__(
        self,
        num_classes: int = 38,
        filters: Sequence[int] = (32, 64, 128, 256),
        kernel_size: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if len(filters) != 4:
            raise ValueError(f"Expected 4 conv block filter sizes, got {filters}")

        padding = kernel_size // 2

        def _make_block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=padding),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
                nn.Dropout2d(p=dropout),
            )

        c1, c2, c3, c4 = filters
        self.features = nn.Sequential(
            _make_block(3, c1),
            _make_block(c1, c2),
            _make_block(c2, c3),
            _make_block(c3, c4),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final Conv2d layer inside the 4th block for Grad-CAM."""
        last_conv = None
        for module in self.features.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise RuntimeError("No Conv2d layer found in AgriScanCNN.")
        return last_conv

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable