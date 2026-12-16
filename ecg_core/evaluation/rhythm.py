"""Window-level AFIB vs other-rhythm (N marker) scores, not event/burden scores."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def score(y, p):
    y, p = np.asarray(y),np.asarray(p)
    if y.shape != p.shape or y.ndim != 1 or not np.isfinite(p).all() or not np.isin(y,[0,1]).all() or np.any((p < 0)|(p > 1)):
        raise ValueError("Invalid binary scores")
    pred = p >= .5
    tp = int(np.sum((y==1)&pred)); fp = int(np.sum((y==0)&pred))
    fn = int(np.sum((y==1)&~pred)); tn = int(np.sum((y==0)&~pred))
    div = lambda a,b: a/b if b else None
    f1 = [div(2*tn,2*tn+fp+fn),div(2*tp,2*tp+fp+fn)]
    both = bool(tp+fn and tn+fp)
    return {"n":len(y),"tp":tp,"fp":fp,"fn":fn,"tn":tn,"afib_support":tp+fn,
            "sensitivity":div(tp,tp+fn),"specificity":div(tn,tn+fp),"ppv":div(tp,tp+fp),
            "afib_f1":f1[1],"macro_f1":sum(f1)/2 if both else None,
            "accuracy":div(tp+tn,len(y)),
            "auroc":float(roc_auc_score(y,p)) if both else None,
            "average_precision":float(average_precision_score(y,p)) if both else None}


def report(y,p,rows):
    rows = list(rows)
    if len(rows) != len(y) or any(r["label"] != int(v) for r,v in zip(rows,y)):
        raise ValueError("Prediction provenance mismatch")
    y,p = np.asarray(y),np.asarray(p)
    groups = {}
    for rid in sorted({r["record_id"] for r in rows}):
        idx = np.array([r["record_id"] == rid for r in rows])
        groups[rid] = score(y[idx],p[idx])
    valid = np.array([r["rr_status"] == "valid" for r in rows],dtype=bool)
    return {"aggregate":score(y,p),"per_record":groups,
            "valid_rr":score(y[valid],p[valid]),"missing_rr":score(y[~valid],p[~valid]),
            "rr_valid_windows":int(valid.sum())}
