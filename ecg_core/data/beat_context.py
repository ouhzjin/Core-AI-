"""Record-local ECG morphology context (no labels or learnable patient identity).

Offline, bidirectional, no use of another recording, no inferred normal label.
Source masks in retrospective cache are not learned quality estimates.
"""
import numpy as np

# Windowed signed similarity, log-amplitude ratio and availability of the two
# adjacent observed beats; robust record-local block morphology, and availability.
FEATURE_NAMES = ("prev_qrs_corr","prev_full_corr","prev_log_rms_ratio","prev_available",
                 "next_qrs_corr","next_full_corr","next_log_rms_ratio","next_available",
                 "template_qrs_corr","template_full_corr","template_log_rms_ratio",
                 "template_available","template_support_fraction")
DIM = len(FEATURE_NAMES)


def _normal(x):
    centered=x-np.mean(x,axis=1,keepdims=True)
    rms=np.sqrt(np.mean(centered**2,axis=1))
    return centered/np.maximum(rms[:,None],1e-6),rms


def _similar(x,z):
    """Signed waveform correlation, including morphology amplitude evidence."""
    xn,xr=_normal(x);zn,zr=_normal(z)
    qn,_=_normal(x[:,65:125]);rn,_=_normal(z[:,65:125])
    return np.stack([np.clip((qn*rn).mean(1),-1,1),
                     np.clip((xn*zn).mean(1),-1,1),
                     np.clip(np.log((xr+1e-6)/(zr+1e-6)),-4,4)],axis=1)


def context_features(x,rr,positions,records,fs,valid=None):
    """Bound observed adjacency by native time and original RR masks.

    Unsupervised template: coordinate-wise median of normalized waveforms from
    OTHER available beats in same 60-second block, using disjoint alternating
    folds to exclude the target. Explicitly unavailable if <4 support beats.
    The template describes prevalent morphology, not a normal-heartbeat label.
    """
    x=np.asarray(x,dtype=np.float32);rr=np.asarray(rr,dtype=np.float32)
    p=np.asarray(positions);r=np.asarray(records);n=len(x)
    valid=np.ones(n,bool) if valid is None else np.asarray(valid,dtype=bool)
    if (x.shape!=(n,200) or rr.shape!=(n,8) or p.shape!=(n,) or r.shape!=(n,) or valid.shape!=(n,)
        or not np.isfinite(x).all() or not np.isfinite(rr).all() or not np.isfinite(fs) or fs<=0
        or not np.issubdtype(p.dtype,np.integer) or np.any(p<0)):
        raise ValueError("Invalid context input")
    out=np.zeros((n,DIM),np.float32)
    if not n:return out
    # Flat/near-flat crops do not supply morphology evidence; never relabel them.
    usable=valid & (np.std(x,axis=1)>1e-5)
    for rec in np.unique(r):
        ids=np.flatnonzero(r==rec)
        order=ids[np.argsort(p[ids],kind="stable")]
        delta=np.diff(p[order])/fs
        if np.any(delta<=0):raise ValueError("Duplicate observed center")
        a,b=order[:-1],order[1:]
        # Both neighboring RR values must correspond to this actual adjacent crop;
        # exclude gaps, missing crops, clipped >3 sec intervals, and cross-record edges.
        good=(delta<=3.) & usable[a]&usable[b] & (rr[a,6]>0.5)&(rr[b,5]>0.5)
        good &= (np.abs(rr[a,1]-delta)<=1.5/fs)&(np.abs(rr[b,0]-delta)<=1.5/fs)
        a=a[good];b=b[good]
        out[b,:3]=_similar(x[b],x[a]);out[b,3]=1
        out[a,4:7]=_similar(x[a],x[b]);out[a,7]=1
        blocks=p[order]//int(round(60*fs))
        for block in np.unique(blocks):
            ids=order[blocks==block]
            for parity in (0,1):
                dest=ids[parity::2];src=ids[1-parity::2]
                src=src[usable[src]]
                dest=dest[usable[dest]]
                if len(src)<4 or not len(dest):continue
                norm,rms=_normal(x[src])
                prototype=np.median(norm,axis=0)*np.median(rms)
                if np.std(prototype)<=1e-5:continue
                out[dest,8:11]=_similar(x[dest],np.broadcast_to(prototype,(len(dest),200)))
                out[dest,11]=1
                out[dest,12]=min(len(src)/30.,1.)
    return out
