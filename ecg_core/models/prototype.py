"""Untrained M0 multi-head wiring prototype. No clinical/validated outputs."""
import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels), nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x+self.net(x))


class PrototypeMultiHead(nn.Module):
    """Shape contract only, with sample-level SQI/QRS, beat class/embedding and segment rhythm.
    Reference QRS indices are supplied during M0 smoke; no detector-to-classifier inference is claimed.
    """
    def __init__(self, leads: int=1, channels: int=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(leads, channels, 9, padding=4),
            nn.BatchNorm1d(channels), nn.GELU(),
            *[ResidualBlock(channels, d) for d in (1,2,4)],
        )
        self.quality = nn.Conv1d(channels, 3, 1)
        self.qrs = nn.Conv1d(channels, 1, 1)
        self.beat = nn.Linear(channels, 6)
        self.embedding = nn.Linear(channels, 128)
        self.rhythm = nn.Linear(channels, 4)

    def forward(self, ecg: torch.Tensor, beat_indices: torch.Tensor, beat_mask: torch.Tensor):
        if ecg.ndim != 3 or beat_indices.ndim != 2 or beat_mask.shape != beat_indices.shape or beat_indices.shape[0] != ecg.shape[0]:
            raise ValueError("Expected ECG [B,C,T], beat indices/mask [B,K]")
        if beat_mask.dtype != torch.bool or beat_indices.dtype != torch.long:
            raise ValueError("Use bool mask and long source-window indices")
        if torch.any(beat_mask & ((beat_indices < 0) | (beat_indices >= ecg.shape[-1]))):
            raise ValueError("A valid beat is outside its window")
        h = self.encoder(ecg)
        safe = torch.where(beat_mask, beat_indices, 0)
        gathered = h.transpose(1,2).gather(1, safe.unsqueeze(-1).expand(-1,-1,h.shape[1]))
        return {
            "quality_logits": self.quality(h),
            "qrs_logits": self.qrs(h).squeeze(1),
            "beat_logits": self.beat(gathered).masked_fill(~beat_mask.unsqueeze(-1),0),
            "embedding": F.normalize(self.embedding(gathered), dim=-1).masked_fill(~beat_mask.unsqueeze(-1),0),
            "rhythm_logits": self.rhythm(h.mean(dim=-1)),
            "beat_mask": beat_mask,
        }


def masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Logits last-axis classes; unlabelled points never contribute negatively."""
    if valid.dtype != torch.bool or valid.shape != labels.shape or logits.shape[:-1] != labels.shape:
        raise ValueError("Incompatible label mask/logit shape")
    return F.cross_entropy(logits[valid], labels[valid]) if torch.any(valid) else logits.sum()*0


def synthetic_training_smoke(device: torch.device, seed: int=20261216) -> dict:
    """One synthetic optimization step demonstrates shapes/finite gradients, not predictive efficacy."""
    torch.manual_seed(seed)
    model = PrototypeMultiHead().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randn(2,1,4000,device=device)
    indices = torch.tensor([[300,900,1900],[250,1100,-1]],device=device)
    mask = indices >= 0
    outputs = model(x,indices,mask)
    qrs = torch.zeros_like(outputs["qrs_logits"])
    for b in range(2):
        qrs[b,indices[b][mask[b]]] = 1
    quality_logits = outputs["quality_logits"].transpose(1,2)
    fake_quality = torch.zeros((2,4000),dtype=torch.long,device=device)
    quality_mask = torch.ones_like(fake_quality,dtype=torch.bool)
    quality_mask[:,1000:1500] = False
    fake_beat = torch.tensor([[0,1,2],[0,2,-1]],device=device)
    fake_rhythm = torch.tensor([0,-1],device=device)
    loss = (F.binary_cross_entropy_with_logits(outputs["qrs_logits"],qrs)
            + masked_cross_entropy(quality_logits,fake_quality,quality_mask)
            + masked_cross_entropy(outputs["beat_logits"],fake_beat,mask)
            + masked_cross_entropy(outputs["rhythm_logits"],fake_rhythm,fake_rhythm>=0))
    opt.zero_grad(); loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Synthetic smoke produced non-finite loss/gradient")
    opt.step()
    return {"status":"passed","synthetic_only":True,"device":str(device),"seed":seed,
            "loss":float(loss.detach().cpu()),"parameters":sum(p.numel() for p in model.parameters()),
            "shapes":{k:list(v.shape) for k,v in outputs.items()}}
