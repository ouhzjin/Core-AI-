"""Independent H6 waveform encoder with raw and RR-fusion heads."""
import torch
from torch import nn


class RhythmNet(nn.Module):
    def __init__(self, rr_features=9):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1,24,15,stride=5,padding=7), nn.GroupNorm(4,24),nn.GELU(),
            nn.Conv1d(24,48,9,stride=3,padding=4),nn.GroupNorm(4,48),nn.GELU(),
            nn.Conv1d(48,64,7,stride=2,padding=3),nn.GroupNorm(4,64),nn.GELU(),
            nn.Conv1d(64,64,7,padding=6,dilation=2),nn.GroupNorm(4,64),nn.GELU(),
            nn.Conv1d(64,64,7,padding=12,dilation=4),nn.GroupNorm(4,64),nn.GELU(),
            nn.Identity())
        self.projection = nn.Sequential(nn.Linear(640,64),nn.GELU())
        self.waveform = nn.Linear(64,2)
        self.fusion = nn.Sequential(nn.Linear(64+rr_features,32),nn.GELU(),nn.Linear(32,2))

    def forward(self,x,rr):
        # Per-window centering/scaling only, never held-out cohort statistics.
        x = x - x.mean(dim=-1,keepdim=True)
        x = (x / x.std(dim=-1,keepdim=True,unbiased=False).clamp_min(.01)).clamp(-15,15)
        z = self.encoder(x)
        h = self.projection(z.reshape(z.shape[0],64,10,25).mean(dim=-1).flatten(1))
        return self.waveform(h),self.fusion(torch.cat((h,rr),dim=1))
