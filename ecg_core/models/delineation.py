"""Small native-rate 1D U-Net with separate waveform span and peak heads."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv1d(cin, cout, 7, padding=3), nn.GroupNorm(4, cout), nn.GELU(),
                         nn.Conv1d(cout, cout, 5, padding=2), nn.GroupNorm(4, cout), nn.GELU())


class DelineationNet(nn.Module):
    def __init__(self, input_channels=1):
        super().__init__()
        self.down = nn.ModuleList([block(input_channels, 12), block(12, 24), block(24, 32)])
        self.mid = block(32, 48)
        self.up = nn.ModuleList([block(48+32, 32), block(32+24, 24), block(24+12, 12)])
        self.span_head = nn.Conv1d(12, 3, 1)
        self.peak_head = nn.Conv1d(12, 3, 1)

    def forward(self, x):
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
            x = F.max_pool1d(x, 2)
        x = self.mid(x)
        for layer, skip in zip(self.up, reversed(skips)):
            x = layer(torch.cat((F.interpolate(x, size=skip.shape[-1], mode="nearest"), skip), dim=1))
        return torch.cat((self.span_head(x), self.peak_head(x)), dim=1)


def masked_loss(logits, target, mask, weights, peak_weight):
    """Equal class weighting only for supervised channels; unknowns contribute zero."""
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none",
                                             pos_weight=weights.view(1, 6, 1))
    counts = mask.sum((0, 2))
    losses = (raw * mask).sum((0, 2)) / counts.clamp(min=1)
    def mean_valid(a, b):
        valid = counts[a:b] > 0
        return (losses[a:b] * valid).sum() / valid.sum().clamp(min=1)
    return mean_valid(0, 3) + peak_weight * mean_valid(3, 6)
