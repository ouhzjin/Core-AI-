"""H1 8-second window classifier; shared-encoder-compatible research prototype."""
import torch
from torch import nn
from .prototype import PrototypeMultiHead


class H1QualityNet(nn.Module):
    """Reuse M0 encoder architecture, train only H1 pooled quality head.

    Input: [B, 1, 2000], finite physical mV at 250Hz. Fixed asinh scaling
    preserves relative amplitude (no per-window standardization).
    Output order: expert consensus classes 1, 2, 3.
    """
    def __init__(self, channels=32):
        super().__init__()
        self.encoder = PrototypeMultiHead(leads=1, channels=channels).encoder
        self.quality_head = nn.Sequential(nn.Linear(2*channels, channels), nn.GELU(),
                                          nn.Linear(channels, 3))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (1, 2000):
            raise ValueError("Expected [B, 1, 2000] 8-second 250Hz ECG")
        h = self.encoder(torch.asinh(x))
        pooled = torch.cat((h.mean(dim=-1), h.amax(dim=-1)), dim=1)
        return self.quality_head(pooled)
