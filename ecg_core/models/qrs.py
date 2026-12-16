"""H2 dense reference beat localization model; research only."""
import torch
from torch import nn
from .prototype import PrototypeMultiHead, ResidualBlock


class H2QRSNet(nn.Module):
    def __init__(self,channels=32):
        super().__init__()
        self.encoder=PrototypeMultiHead(leads=1,channels=channels).encoder
        self.context=nn.Sequential(ResidualBlock(channels,8),ResidualBlock(channels,16))
        self.qrs=nn.Conv1d(channels,1,1)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1]!=1 or x.shape[2]<16:
            raise ValueError("Expected [batch,1,time] physical mV waveform")
        return self.qrs(self.context(self.encoder(torch.asinh(x)))).squeeze(1)


def masked_qrs_loss(logits,target,valid,pos_weight):
    if logits.shape != target.shape or valid.shape!=target.shape or valid.dtype!=torch.bool:
        raise ValueError("Invalid QRS logits/target/mask shapes")
    if not torch.any(valid):
        raise ValueError("No valid loss samples")
    z=logits[valid]; y=target[valid].float()
    bce=nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=pos_weight)
    p=torch.sigmoid(z)
    dice=1-(2*(p*y).sum()+1)/((p+y).sum()+1)
    return bce+0.5*dice
