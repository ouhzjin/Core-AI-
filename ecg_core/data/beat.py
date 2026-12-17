"""H4 beat-level input contract on the immutable M1b MIT-BIH cache.

Oracle input uses reference positions and RR; detected mode uses only detected
positions/RR. Source masks define research score availability, not H1 decisions.
"""
import numpy as np

from .labels import BEAT_CLASSES
from .mitdb_qrs import SOURCE_FS, WORK_FS, SPLITS, source_to_work, load_dataset

RR_FEATURE_NAMES=("previous_rr_s","next_rr_s","local_median_rr_s",
                  "previous_relative_rr","next_relative_rr",
                  "previous_valid","next_valid","median_valid")


def validate_config(cfg):
    if (cfg["purpose"],cfg["dataset"],cfg["version"])!=("h4_reference_centered_beat_research_pilot","mitdb","1.0.0"):
        raise ValueError("Unexpected pilot scope")
    if cfg["classes"]!=list(BEAT_CLASSES) or cfg["work_sampling_rate_hz"]!=WORK_FS:
        raise ValueError("Class order or sampling rate changed")
    if (cfg["pre_samples"],cfg["post_samples"],cfg["rr_context_intervals"],cfg["cascade_tolerance_ms"])!=(90,110,4,50):
        raise ValueError("Frozen H4 input/score protocol changed")
    t=cfg["training"]
    if t["embedding_dim"]!=128:
        raise ValueError("H5 embedding contract is 128 dimensions")
    for name,lo,hi in (("epochs",1,50),("batch_size",2,256),("channels",8,64)):
        if not isinstance(t[name],int) or not lo<=t[name]<=hi:
            raise ValueError(f"Invalid {name}")
    if not 0<t["learning_rate"]<=.01 or not 0<=t["weight_decay"]<=.1:
        raise ValueError("Invalid optimizer config")


def rr_features(positions, valid, context=4, source_fs=SOURCE_FS):
    """Seconds + relative RR + explicit masks; no inferred RR across masked gaps."""
    positions=np.asarray(positions,dtype=np.int64)
    valid=np.asarray(valid)
    if valid.ndim!=1 or valid.dtype!=bool or positions.ndim!=1 or np.any(np.diff(positions)<=0):
        raise ValueError("Invalid ordered positions or source mask")
    if np.any(positions<0) or np.any(positions>=len(valid)):
        raise ValueError("Position outside source")
    if not np.isfinite(source_fs) or source_fs<=0:raise ValueError('Invalid native sample rate')
    n=len(positions); feats=np.zeros((n,len(RR_FEATURE_NAMES)),dtype=np.float32)
    if n<2:
        return feats
    invalid=np.concatenate(([0],np.cumsum(~valid,dtype=np.int64)))
    interval_ok=(invalid[positions[1:]+1]-invalid[positions[:-1]])==0
    intervals=np.diff(positions)/source_fs
    for i in range(n):
        past=i>0 and interval_ok[i-1]
        future=i<n-1 and interval_ok[i]
        if past:
            feats[i,0]=min(intervals[i-1],5.);feats[i,5]=1
        if future:
            feats[i,1]=min(intervals[i],5.);feats[i,6]=1
        # Collect only a contiguous context before/after this point.
        local=[]
        for j in range(i-1,max(-1,i-1-context),-1):
            if not interval_ok[j]: break
            local.append(intervals[j])
        for j in range(i,min(n-1,i+context)):
            if not interval_ok[j]: break
            local.append(intervals[j])
        if local:
            median=float(np.median(local));feats[i,2]=min(median,5.);feats[i,7]=1
            if past: feats[i,3]=min(intervals[i-1]/median,5.)
            if future: feats[i,4]=min(intervals[i]/median,5.)
    return feats


def extract_record(record,meta,positions,cfg,labels=None):
    """Keep all valid centres with complete morphology crop; report excluded counts."""
    positions=np.asarray(positions,dtype=np.int64)
    if positions.ndim!=1 or np.any(np.diff(positions)<=0):
        raise ValueError("Beat positions must be unique, sorted source indices")
    if np.any(positions<0) or np.any(positions>=len(record["raw"])):
        raise ValueError("Beat centre outside recording")
    if labels is not None:
        labels=np.asarray(labels)
        if labels.shape!=positions.shape or not np.isin(labels,BEAT_CLASSES).all():
            raise ValueError("Unknown or missing supervised reference label")
    feat=rr_features(positions,record["valid"],cfg["rr_context_intervals"])
    centres=source_to_work(positions);pre=cfg["pre_samples"];post=cfg["post_samples"]
    x=[];rr=[];rows=[];y=[];excluded={"masked_centre":0,"incomplete_crop":0}
    for i,(src,centre) in enumerate(zip(positions,centres)):
        if not record["valid"][src]:
            excluded["masked_centre"]+=1;continue
        a=int(centre)-pre;b=int(centre)+post
        if a<0 or b>len(record["work"]):
            excluded["incomplete_crop"]+=1;continue
        wave=record["work"][a:b]
        if wave.shape!=(pre+post,) or not np.isfinite(wave).all():
            raise ValueError("Nonfinite or malformed morphology segment")
        x.append(wave);rr.append(feat[i])
        row={"record_id":meta["record_id"],"patient_group":meta["patient_group"],"split":meta["split"],
             "lead":meta["lead"],"source_sample":int(src),"source_fs_hz":SOURCE_FS,
             "work_centre":int(centre),"work_start":a,"work_end_exclusive":b,
             "work_fs_hz":WORK_FS,"rr_features":feat[i].tolist(),
             "reference_centered":labels is not None,
             "source_mask_fraction_in_crop":float(record["work_valid"][a:b].mean())}
        if labels is not None:
            lab=str(labels[i]);row["reference_class"]=lab;y.append(BEAT_CLASSES.index(lab))
        rows.append(row)
    return (np.asarray(x,dtype=np.float32).reshape(-1,pre+post),
            np.asarray(rr,dtype=np.float32).reshape(-1,len(RR_FEATURE_NAMES)),
            np.asarray(y,dtype=np.int64) if labels is not None else None,rows,excluded)


def build_oracle_dataset(dataset_dir,cfg):
    validate_config(cfg)
    records,manifest=load_dataset(dataset_dir)
    parts={}
    exclusions={}
    for split in SPLITS:
        xs=[];rs=[];ys=[];all_rows=[];exclusions[split]={}
        for rid,(record,meta) in records.items():
            if meta["split"]!=split:continue
            x,rr,y,rows,excluded=extract_record(record,meta,record["ref"],cfg,record["labels"])
            xs.append(x);rs.append(rr);ys.append(y);all_rows.extend(rows)
            exclusions[split][rid]=excluded
        if not all_rows:raise ValueError(f"No scored beat examples in {split}")
        parts[split]=(np.concatenate(xs),np.concatenate(rs),np.concatenate(ys),all_rows)
    groups=[{r["patient_group"] for r in parts[s][3]} for s in SPLITS]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Beat-level leakage between patient splits")
    return parts,records,manifest,exclusions


def inventory(parts):
    return {s:{"beats":len(part[2]),"subjects":sorted({r["patient_group"] for r in part[3]}),
               "reference_counts":{c:int(np.sum(part[2]==i)) for i,c in enumerate(BEAT_CLASSES)}}
            for s,part in parts.items()}
