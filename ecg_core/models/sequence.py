"""Offline temporal residual H4 and parallel H8 membership logits."""
import torch
from torch import nn
import torch.nn.functional as F


class SequenceHeads(nn.Module):
    def __init__(self, features=27, channels=64, classes=6, kinds=10, joint=True):
        super().__init__()
        self.joint=joint
        self.input=nn.Conv1d(features,channels,1)
        self.layers=nn.ModuleList([nn.Conv1d(channels,channels,3,padding=d,dilation=d) for d in (1,2,4,8,16)])
        self.events=nn.Conv1d(channels,kinds,1)
        self.beats=nn.Conv1d(channels,classes,1)
        nn.init.zeros_(self.beats.weight);nn.init.zeros_(self.beats.bias)

    def forward(self, x, base, valid, active):
        mask=valid[:,None,:].to(x.dtype)
        z=F.gelu(self.input(x.transpose(1,2)))*mask
        for layer in self.layers:
            z=(z+F.gelu(layer(z)))*mask
        event=self.events(z).transpose(1,2)
        beat=base.clamp_min(1e-8).log()
        if self.joint:
            beat=beat+self.beats(z).transpose(1,2)
        return beat.masked_fill(~active,-1e4),event
