"""A small 1D ResNet for 12-lead ECGs."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two convolutions plus a skip connection."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()

        # If the shape changes, the skip path must be reshaped too, or we can't add them.
        self.skip = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.skip(x))   # <- the skip connection


class ECGResNet(nn.Module):
    """Input: (batch, leads, 1000). Output: (batch, 5) raw scores called logits."""

    def __init__(self, n_leads=12, n_classes=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 32, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 256, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(256, n_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)


if __name__ == "__main__":
    model = ECGResNet()
    fake_ecgs = torch.randn(4, 12, 1000)          # 4 random "ECGs"
    output = model(fake_ecgs)
    n_params = sum(p.numel() for p in model.parameters())
    print("Input shape: ", tuple(fake_ecgs.shape))
    print("Output shape:", tuple(output.shape))
    print(f"Parameters:   {n_params:,}")
    print(f"Size (float32): {n_params * 4 / 1e6:.1f} MB")