"""H4 local morphology/RR plus an optional independent context feature branch."""
import torch
from torch import nn
import torch.nn.functional as F
from ecg_core.models.prototype import PrototypeMultiHead
from ecg_core.data.beat_context import DIM
from ecg_core.data.labels import BEAT_CLASSES


class ContextBeatNet(nn.Module):
    def __init__(self,channels=32,use_context=True):
        super().__init__()
        self.use_context=use_context
        self.encoder=PrototypeMultiHead(leads=1,channels=channels).encoder
        self.morph=nn.Sequential(nn.AdaptiveAvgPool1d(8),nn.Flatten(),
            nn.Linear(channels*8,128),nn.LayerNorm(128))
        self.rr=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,32),nn.GELU())
        if use_context:self.context=nn.Sequential(nn.Linear(DIM,48),nn.GELU(),nn.LayerNorm(48),nn.Linear(48,32),nn.GELU())
        self.classifier=nn.Sequential(nn.Linear(160+32*int(use_context),64),nn.GELU(),nn.Dropout(.15),
                                      nn.Linear(64,len(BEAT_CLASSES)))

    def forward(self,x,rr,context):
        if x.ndim!=3 or x.shape[1:]!=(1,200) or rr.shape!=(len(x),8) or context.shape!=(len(x),DIM):
            raise ValueError("Invalid beat/context tensor shape")
        e=F.normalize(self.morph(self.encoder(torch.asinh(x))),dim=1)
        a=[e,self.rr(rr)]
        if self.use_context:a.append(self.context(context))
        return self.classifier(torch.cat(a,dim=1))
