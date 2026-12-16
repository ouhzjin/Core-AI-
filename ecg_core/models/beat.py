"""H4 morphology + RR head; exports an independent morphology embedding for H5."""
import torch
from torch import nn
import torch.nn.functional as F

from .prototype import PrototypeMultiHead
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.data.beat import RR_FEATURE_NAMES


class H4BeatNet(nn.Module):
    def __init__(self,channels=32,embedding_dim=128):
        super().__init__()
        self.encoder=PrototypeMultiHead(leads=1,channels=channels).encoder
        self.morph=nn.Sequential(nn.AdaptiveAvgPool1d(8),nn.Flatten(),
                                 nn.Linear(channels*8,embedding_dim),nn.LayerNorm(embedding_dim))
        self.rr=nn.Sequential(nn.Linear(len(RR_FEATURE_NAMES),32),nn.GELU(),nn.Linear(32,32),nn.GELU())
        self.classifier=nn.Sequential(nn.Linear(embedding_dim+32,64),nn.GELU(),nn.Dropout(.15),
                                      nn.Linear(64,len(BEAT_CLASSES)))

    def forward(self,wave,rr):
        if wave.ndim!=3 or wave.shape[1:]!=(1,200) or rr.ndim!=2 or rr.shape!=(len(wave),len(RR_FEATURE_NAMES)):
            raise ValueError("Expected morphology [B,1,200] and RR [B,8]")
        morph=self.morph(self.encoder(torch.asinh(wave)))
        embedding=F.normalize(morph,dim=1)
        logits=self.classifier(torch.cat((embedding,self.rr(rr)),dim=1))
        return {"logits":logits,"embedding":embedding}


def active_logits(logits,active):
    if active.dtype!=torch.bool or active.ndim!=1 or active.shape[0]!=logits.shape[1] or not torch.any(active):
        raise ValueError("Invalid train-class mask")
    return logits.masked_fill(~active[None,:],-1e9)
