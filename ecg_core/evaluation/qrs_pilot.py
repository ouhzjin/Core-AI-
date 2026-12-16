"""Record-level H2 research scoring and overlap decoding on canonical indices."""
import numpy as np
from scipy.signal import find_peaks

from ecg_core.data.mitdb_qrs import SOURCE_FS,WORK_FS,work_to_source
from .qrs import QRSMatch, match_beats, summarize


def window_starts(length,width,stride):
    """Cover entire finite record, including final tail; no overlapping output IDs."""
    if not 0<stride<=width<=length:
        raise ValueError("Invalid inference window geometry")
    starts=list(range(0,length-width+1,stride))
    if starts[-1]!=length-width:
        starts.append(length-width)
    return starts


def stitch_probabilities(length,starts,pieces):
    """Combine overlapping probabilities, not independently decoded beat lists."""
    if len(starts)!=len(pieces) or not len(starts):
        raise ValueError("Missing inference pieces")
    total=np.zeros(length,dtype=np.float64); weights=np.zeros(length,dtype=np.float64)
    for a,part in zip(starts,pieces):
        part=np.asarray(part,dtype=float)
        if part.ndim!=1 or not len(part) or a<0 or a+len(part)>length or not np.isfinite(part).all() or np.any((part<0)|(part>1)):
            raise ValueError("Invalid piece")
        # Nonzero taper ensures true record edges remain covered, but they
        # are separately excluded by the fixed evaluation-edge mask.
        w=np.maximum(np.hanning(len(part)),.05)
        total[a:a+len(part)]+=part*w
        weights[a:a+len(part)]+=w
    if np.any(weights<=0):
        raise ValueError("Inference gap")
    return (total/weights).astype(np.float32)


def decode_qrs(probability,threshold,refractory_ms,source_length):
    p=np.asarray(probability,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid QRS probability")
    if not 0<threshold<1 or refractory_ms<=0:
        raise ValueError("Invalid decoder settings")
    peaks,_=find_peaks(np.pad(p,(1,1),constant_values=-1),height=threshold,
                       distance=max(1,round(WORK_FS*refractory_ms/1000)))
    native=work_to_source(peaks-1)
    if np.any(native<0) or np.any(native>=source_length):
        raise ValueError("Decoded beat outside source range")
    return np.unique(native).astype(np.int64)


def valid_segments(mask):
    mask=np.asarray(mask)
    if mask.ndim!=1 or mask.dtype!=bool:
        raise ValueError("Invalid scoring mask")
    changes=np.diff(np.pad(mask.astype(np.int8),(1,1)))
    return zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))


def score_record(reference,predicted,valid,tolerance_ms):
    ref=np.asarray(reference,dtype=np.int64);pred=np.asarray(predicted,dtype=np.int64)
    if np.any(ref<0) or np.any(pred<0) or np.any(ref>=len(valid)) or np.any(pred>=len(valid)):
        raise ValueError("Coordinates outside source record")
    pairs=[];misses=[];false=[]
    for start,stop in valid_segments(valid):
        # Matching cannot cross an unknown/masked interval.
        match=match_beats(ref[(ref>=start)&(ref<stop)],pred[(pred>=start)&(pred<stop)],SOURCE_FS,tolerance_ms)
        pairs.extend(match.pairs);misses.extend(match.misses);false.extend(match.false_detections)
    return QRSMatch(tuple(pairs),tuple(misses),tuple(false))


def aggregate(rows):
    tp=sum(r["tp"] for r in rows);fp=sum(r["fp"] for r in rows);fn=sum(r["fn"] for r in rows)
    return {"tp":tp,"fp":fp,"fn":fn,"sensitivity":tp/(tp+fn) if tp+fn else None,
            "ppv":tp/(tp+fp) if tp+fp else None,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "timing_mae_ms":sum(r["tp"]*r["timing_mae_ms"] for r in rows if r["tp"])/tp if tp else None,
            "timing_bias_ms":sum(r["tp"]*r["timing_bias_ms"] for r in rows if r["tp"])/tp if tp else None}


def evaluate(records,predictions,tolerance_ms):
    rows=[]
    for rid,(a,meta) in records.items():
        pred=predictions[rid];match=score_record(a["ref"],pred,a["valid"],tolerance_ms)
        hit={r for r,_ in match.pairs}
        misses=set(match.misses)
        classes={}
        for label in sorted(set(a["labels"].tolist())):
            refs=a["ref"][a["labels"]==label]
            tp=sum(int(r in hit) for r in refs)
            fn=sum(int(r in misses) for r in refs)
            classes[label]={"tp":tp,"fn":fn,"sensitivity":tp/(tp+fn) if tp+fn else None}
        row={"record_id":rid,"patient_group":meta["patient_group"],"lead":meta["lead"],
             "native_fs_hz":SOURCE_FS,"reference_beats":len(a["ref"]),
             "excluded_reference_beats":int((~a["valid"][a["ref"]]).sum()),
             "excluded_predictions":int((~a["valid"][pred]).sum()),
             "scored_seconds":float(a["valid"].sum()/SOURCE_FS),
             "by_reference_beat_class":classes,**summarize(match,SOURCE_FS)}
        rows.append(row)
    subjects=sorted({r["patient_group"] for r in rows})
    classes={}
    for label in sorted({c for r in rows for c in r["by_reference_beat_class"]}):
        tp=sum(r["by_reference_beat_class"].get(label,{}).get("tp",0) for r in rows)
        fn=sum(r["by_reference_beat_class"].get(label,{}).get("fn",0) for r in rows)
        classes[label]={"tp":tp,"fn":fn,"sensitivity":tp/(tp+fn) if tp+fn else None}
    return {"tolerance_ms":tolerance_ms,"aggregate":aggregate(rows),"records":rows,
            "by_subject":{s:aggregate([r for r in rows if r["patient_group"]==s]) for s in subjects},
            "by_reference_beat_class":classes}
