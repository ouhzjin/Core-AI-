"""H8 coarse beat sequence candidates, not clinical diagnoses."""
from collections import Counter
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

CLASSES=("N","S","V","F","P","U")
USABLE={"N","S","V"}
KINDS=tuple(f"{label}_{kind}" for label in ("S","V") for kind in ("BIGEMINY","TRIGEMINY","PAIR","TRIPLET","RUN_4PLUS"))
SCORES=("exact_evidence","anchor_overlap")


def validate_config(c):
    expected=("0.1.0","h8_coarse_beat_pattern_candidate_pilot",360,50,3.0,3,.5)
    keys=("schema_version","purpose","source_fs_hz","matching_tolerance_ms","max_adjacent_rr_seconds","min_periodic_anchors","anchor_jaccard_threshold")
    if tuple(c[k] for k in keys)!=expected or c["gates"]!={"argmax":0.0,"score_gate_0p7":0.7}:
        raise ValueError("Unexpected H8 v0.1 protocol")
    if len(c["h4_metrics_sha256"])!=64:
        raise ValueError("Missing frozen H4 digest")


def make_stream(positions, mask, classifications, threshold=0.):
    """Every input center stays represented. None is an explicit barrier."""
    pos=np.asarray(positions);mask=np.asarray(mask)
    if mask.ndim!=1 or mask.dtype!=bool or pos.ndim!=1 or pos.dtype.kind not in "iu" or np.any(np.diff(pos)<=0) or np.any((pos<0)|(pos>=len(mask))) or not 0<=threshold<=1:
        raise ValueError("Invalid native positions, mask or gate")
    if not set(classifications)<=set(map(int,pos)):
        raise ValueError("Classification not in position inventory")
    rows=[]
    for s in pos:
        s=int(s);label,score=classifications.get(s,(None,None))
        if label is not None and label not in CLASSES:
            raise ValueError("Unknown beat class")
        if score is not None and (not math.isfinite(score) or not 0<=score<=1):
            raise ValueError("Invalid beat score")
        if not mask[s]:state,reason=None,"source_mask"
        elif label is None:state,reason=None,"classification_unavailable"
        elif label not in USABLE:state,reason=None,"unsupported_pattern_class"
        elif score is not None and score<threshold:state,reason=None,"low_score"
        else:state,reason=label,"usable"
        rows.append({"source_sample":s,"class":label,"score":score,"pattern_state":state,"availability":reason})
    return rows


def segments(rows,mask,fs,max_rr_seconds):
    """Split on unknown observations, any invalid source sample, or long observed gap.
    Missing detections not explicit in the signal cannot be magically recovered.
    """
    mask=np.asarray(mask);bad=np.r_[0,np.cumsum(~mask,dtype=np.int64)]
    out=[];part=[]
    for r in rows:
        p=r["source_sample"];c=r["pattern_state"]
        if c is None:
            if part:out.append(part)
            part=[];continue
        if c not in USABLE or not mask[p]:
            raise ValueError("Usable beat violates state/mask")
        if part:
            a=part[-1]["source_sample"]
            if p<=a:raise ValueError("Unordered observations")
            if p-a>fs*max_rr_seconds or bad[p+1]!=bad[a]:
                out.append(part);part=[]
        part.append(r)
    if part:out.append(part)
    return out


def _event(part,i,j,anchors,kind):
    members=part[i:j+1]
    return {"kind":kind,"start_sample":members[0]["source_sample"],"end_sample_exclusive":members[-1]["source_sample"]+1,
            "member_samples":[r["source_sample"] for r in members],
            "ectopic_samples":[part[k]["source_sample"] for k in anchors],
            "ectopic_count":len(anchors),"onset_censored":i==0,"offset_censored":j==len(part)-1,
            "requires_review":True}


def detect_patterns(rows,mask,cfg):
    """Maximal runs of same coarse E and E-(N)^k-E periodic chains.
    Each output starts/ends at observed ectopic anchor centers, NOT clinical onset.
    """
    fs=cfg["source_fs_hz"]; events=[]
    for part in segments(rows,mask,fs,cfg["max_adjacent_rr_seconds"]):
        labels=[r["pattern_state"] for r in part]
        n=len(part)
        for ect in ("S","V"):
            # Exact observed maximal consecutive runs, not overlapping pairs within runs.
            i=0
            while i<n:
                if labels[i]!=ect:i+=1;continue
                j=i+1
                while j<n and labels[j]==ect:j+=1
                if j-i>=2:
                    kind="PAIR" if j-i==2 else "TRIPLET" if j-i==3 else "RUN_4PLUS"
                    events.append(_event(part,i,j-1,list(range(i,j)),ect+"_"+kind))
                i=j
            for k,name in ((1,"BIGEMINY"),(2,"TRIGEMINY")):
                step=k+1
                def link(i):
                    return i>=0 and i+step<n and labels[i]==ect and labels[i+step]==ect and labels[i+1:i+step]==["N"]*k
                for i in range(n):
                    if not link(i) or link(i-step):continue
                    j=i
                    while link(j):j+=step
                    anchors=list(range(i,j+1,step))
                    if len(anchors)>=cfg["min_periodic_anchors"]:
                        event=_event(part,i,j,anchors,ect+"_"+name)
                        # A chain may continue beyond a segment even if the last
                        # observed beat is N; mark incomplete potential next cycle.
                        event["onset_censored"]=i<step and labels[:i]==["N"]*i
                        event["offset_censored"]=n-1-j<step and labels[j+1:]==["N"]*(n-1-j)
                        events.append(event)
    return sorted(events,key=lambda e:(e["start_sample"],e["kind"],e["end_sample_exclusive"]))


def match_pattern_events(ref,pred,position_to_ref,mode,threshold=.5):
    """Strict exact member alignment, or relaxed anchor Jaccard diagnostic.
    Mapping is evaluation-only. Unmatched detected anchors count in union.
    Maximize match count first, then total Jaccard/quality.
    """
    if mode not in SCORES or not 0<threshold<=1:raise ValueError("Invalid matching protocol")
    if not ref or not pred:return []
    w=np.zeros((len(ref),len(pred)));ok=np.zeros_like(w,dtype=bool)
    for i,r in enumerate(ref):
        ra=set(r["ectopic_samples"])
        for j,p in enumerate(pred):
            if r["kind"]!=p["kind"]:continue
            mapped=[position_to_ref.get(v) for v in p["ectopic_samples"]]
            overlap=len(ra & set(mapped));union=len(ra)+len(mapped)-overlap
            jac=overlap/union if union else 0.
            exact=[position_to_ref.get(v) for v in p["member_samples"]]==r["member_samples"]
            good=exact if mode=="exact_evidence" else jac>=threshold
            if good:ok[i,j]=True;w[i,j]=1+jac/(max(w.shape)+1)
    a,b=linear_sum_assignment(-w)
    out=[]
    for i,j in zip(a,b):
        if not ok[i,j]:continue
        r,p=ref[i],pred[j]
        overlap=len(set(r["ectopic_samples"]) & {position_to_ref.get(v) for v in p["ectopic_samples"]})
        jac=overlap/(len(r["ectopic_samples"])+len(p["ectopic_samples"])-overlap)
        out.append({"reference_index":int(i),"candidate_index":int(j),"anchor_jaccard":jac,
                    "exact_evidence":[position_to_ref.get(v) for v in p["member_samples"]]==r["member_samples"]})
    return out


def score_events(ref,pred,matches):
    def counts(events):return Counter(e["kind"] for e in events)
    r,p=counts(ref),counts(pred);m=Counter(ref[v["reference_index"]]["kind"] for v in matches)
    if len({v["reference_index"] for v in matches})!=len(matches) or len({v["candidate_index"] for v in matches})!=len(matches):
        raise ValueError("Nonunique event match")
    return {k:{"tp":m[k],"fp":p[k]-m[k],"fn":r[k]-m[k],
               "reference_censored":sum(e["kind"]==k and (e["onset_censored"] or e["offset_censored"]) for e in ref),
               "candidate_censored":sum(e["kind"]==k and (e["onset_censored"] or e["offset_censored"]) for e in pred)}
            for k in KINDS}


def summarize(rows):
    raw={k:Counter() for k in KINDS}
    for r in rows:
        for k in KINDS:raw[k].update(r[k])
    def metrics(c):
        tp,fp,fn=c["tp"],c["fp"],c["fn"]
        ratio=lambda n,d:n/d if d else None
        return {"tp":tp,"fp":fp,"fn":fn,"reference_events":tp+fn,"candidate_events":tp+fp,
                "reference_censored":c["reference_censored"],"candidate_censored":c["candidate_censored"],
                "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn)}
    total=Counter()
    for c in raw.values():total.update(c)
    by_kind={k:metrics(v) for k,v in raw.items()}
    present=[v["f1"] for v in by_kind.values() if v["reference_events"]]
    return {"micro":metrics(total),"by_kind":by_kind,"macro_f1_reference_present":float(np.mean(present)) if present else None,
            "reference_absent_kinds":[k for k,v in by_kind.items() if not v["reference_events"]]}


def inventory(rows):
    a=Counter(r["availability"] for r in rows)
    return {"centers":len(rows),"usable_centers":a["usable"],"availability":dict(sorted(a.items())),
            "usable_by_class":dict(sorted(Counter(r["pattern_state"] for r in rows if r["pattern_state"] is not None).items()))}
