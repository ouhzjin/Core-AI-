"""H4 six-class oracle and detected-cascade research metrics."""
import numpy as np
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.evaluation.qrs_pilot import score_record


def _ratio(n,d):
    return float(n/d) if d else None


def summarize_counts(tp,fp,fn,active):
    scores={}
    for i,c in enumerate(BEAT_CLASSES):
        a,b,d=int(tp[i]),int(fp[i]),int(fn[i])
        scores[c]={"tp":a,"fp":b,"fn":d,"support":a+d,
                   "precision":_ratio(a,a+b),"recall":_ratio(a,a+d),
                   "f1":_ratio(2*a,2*a+b+d),"trained":bool(active[i])}
    present=[x["f1"] for x in scores.values() if x["support"]]
    a,b,d=sum(tp),sum(fp),sum(fn)
    return {"per_class":scores,"micro_f1":_ratio(2*a,2*a+b+d),
            "macro_f1_reference_present":float(np.mean(present)) if present else None,
            "macro_f1_all_6":float(np.mean(present)) if len(present)==6 else None,
            "missing_reference_classes":[c for c,x in scores.items() if not x["support"]],
            "unsupported_reference_classes":[c for c,x in scores.items() if x["support"] and not x["trained"]]}


def classification_metrics(y,pred,active):
    y=np.asarray(y);pred=np.asarray(pred);active=np.asarray(active,dtype=bool)
    k=len(BEAT_CLASSES)
    if y.ndim!=1 or y.shape!=pred.shape or not len(y) or active.shape!=(k,):
        raise ValueError("Invalid classification arrays")
    if not np.isin(y,np.arange(k)).all() or not np.isin(pred,np.arange(k)).all():
        raise ValueError("Unknown class index")
    if not active[pred.astype(int)].all():raise ValueError("Predicted an unsupported class")
    cm=np.zeros((k,k),dtype=np.int64)
    np.add.at(cm,(y.astype(int),pred.astype(int)),1)
    tp=cm.diagonal();fp=cm.sum(axis=0)-tp;fn=cm.sum(axis=1)-tp
    return {"beats":int(len(y)),"accuracy":float(np.mean(y==pred)),
            "class_order":list(BEAT_CLASSES),"confusion_matrix":cm.tolist(),
            **summarize_counts(tp,fp,fn,active)}


def by_subject(y,pred,rows,active):
    groups=np.asarray([r["patient_group"] for r in rows])
    if len(groups)!=len(y):raise ValueError("Row alignment mismatch")
    return {str(g):classification_metrics(np.asarray(y)[groups==g],np.asarray(pred)[groups==g],active)
            for g in sorted(set(groups))}


def cascade_scores(record,positions,pred,active,tolerance_ms=50):
    """Match once by time, then count class errors AND unmatched locations."""
    positions=np.asarray(positions,dtype=np.int64);pred=np.asarray(pred,dtype=np.int64)
    if positions.ndim!=1 or pred.shape!=positions.shape or not np.isin(pred,np.arange(len(BEAT_CLASSES))).all():
        raise ValueError("Invalid detected beat class list")
    if len(positions) and np.any(np.diff(positions)<=0):
        raise ValueError("Duplicate/unordered detected coordinates")
    if not np.asarray(active,dtype=bool)[pred].all():
        raise ValueError("Unsupported predicted class")
    lookup={int(p):int(c) for p,c in zip(positions,pred)}
    truth={int(p):BEAT_CLASSES.index(str(c)) for p,c in zip(record["ref"],record["labels"])}
    match=score_record(record["ref"],positions,record["valid"],tolerance_ms)
    n=len(BEAT_CLASSES)
    tp=np.zeros(n,dtype=np.int64);fp=tp.copy();fn=tp.copy();matched_true=[];matched_pred=[]
    for r,p in match.pairs:
        a,b=truth[r],lookup[p];matched_true.append(a);matched_pred.append(b)
        if a==b:tp[a]+=1
        else:fn[a]+=1;fp[b]+=1
    for r in match.misses:fn[truth[r]]+=1
    for p in match.false_detections:fp[lookup[p]]+=1
    return {"tp":tp,"fp":fp,"fn":fn,"matched_true":matched_true,"matched_pred":matched_pred,
            "location_tp":len(match.pairs),"location_fp":len(match.false_detections),"location_fn":len(match.misses)}


def aggregate_cascade(rows,active):
    n=len(BEAT_CLASSES);tp=np.zeros(n,dtype=np.int64);fp=tp.copy();fn=tp.copy();y=[];p=[]
    for r in rows:
        tp+=r["tp"];fp+=r["fp"];fn+=r["fn"];y.extend(r["matched_true"]);p.extend(r["matched_pred"])
    a=sum(r["location_tp"] for r in rows);b=sum(r["location_fp"] for r in rows);d=sum(r["location_fn"] for r in rows)
    return {"location_tp":a,"location_fp":b,"location_fn":d,"location_f1":_ratio(2*a,2*a+b+d),
            "matched_only":classification_metrics(y,p,active) if y else None,
            "end_to_end":summarize_counts(tp,fp,fn,active)}
