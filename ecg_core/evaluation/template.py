"""Template diagnostics: reference classes are a proxy, not morphology ground truth."""
import numpy as np
from ecg_core.data.labels import BEAT_CLASSES


def ratio(n,d):
    return float(n/d) if d else None


def choose2(n):
    return n*(n-1)//2


def record_metrics(assignment, references, valid, min_repeated=3):
    """Unmatched detections are None; no label is manufactured for them."""
    labels=np.asarray(assignment,dtype=np.int64)
    ref=np.asarray(references,dtype=object)
    valid=np.asarray(valid,dtype=bool)
    if labels.ndim!=1 or ref.shape!=labels.shape or valid.shape!=labels.shape:
        raise ValueError("Template metric observation mismatch")
    if len(labels) and labels.min()<0:
        raise ValueError("Unrepresented observation")
    if any(v is not None and v not in BEAT_CLASSES for v in ref):
        raise ValueError("Unknown reference class")
    support={c:int(np.sum(ref==c)) for c in BEAT_CLASSES};mixed=dict.fromkeys(BEAT_CLASSES,0)
    true_pairs=sum(choose2(n) for n in support.values()); predicted_pairs=correct_pairs=majority=0
    units=0;repeated=0;clusters=[];multi=0
    for k in np.unique(labels):
        m=labels==k; n=int(m.sum()); counts={c:int(np.sum(ref[m]==c)) for c in BEAT_CLASSES}
        matched=sum(counts.values());units+=1
        if n>=min_repeated:repeated+=1;multi+=n
        predicted_pairs+=choose2(matched)
        correct_pairs+=sum(choose2(v) for v in counts.values())
        majority+=max(counts.values(),default=0)
        is_mixed=sum(v>0 for v in counts.values())>1
        if is_mixed:
            for c,v in counts.items(): mixed[c]+=v
        clusters.append({"unit_index":int(k),"member_count":n,"matched_reference_members":matched,
                         "unmatched_detections":n-matched,"reference_class_counts":counts,
                         "mixed_reference_class":is_mixed})
    matched=sum(support.values());n=len(labels)
    return {"input_beats":n,"eligible_beats":int(valid.sum()),"isolated_scope_or_flat":int((~valid).sum()),
            "review_units":units,"repeated_templates":repeated,"beats_in_repeated_templates":multi,
            "matched_reference_beats":matched,"unmatched_detections":n-matched,
            "reference_class_support":support,"mixed_template_members_by_class":mixed,
            "same_reference_pairs":true_pairs,"same_template_reference_pairs":predicted_pairs,
            "same_class_same_template_pairs":correct_pairs,"majority_reference_members":majority,
            "reference_pair_precision":ratio(correct_pairs,predicted_pairs),
            "reference_pair_recall":ratio(correct_pairs,true_pairs),
            "reference_pair_f1":ratio(2*correct_pairs,true_pairs+predicted_pairs),
            "reference_majority_purity":ratio(majority,matched),
            "review_unit_compression_upper_bound":ratio(n,units),
            "clusters":clusters}


def aggregate_records(rows):
    keys=("input_beats","eligible_beats","isolated_scope_or_flat","review_units","repeated_templates",
          "beats_in_repeated_templates","matched_reference_beats","unmatched_detections",
          "same_reference_pairs","same_template_reference_pairs","same_class_same_template_pairs","majority_reference_members")
    v={k:sum(r[k] for r in rows) for k in keys}
    for k in ("reference_class_support","mixed_template_members_by_class"):
        v[k]={c:sum(r[k][c] for r in rows) for c in BEAT_CLASSES}
    a,b,d=v["same_class_same_template_pairs"],v["same_template_reference_pairs"],v["same_reference_pairs"]
    f1=[r["reference_pair_f1"] for r in rows if r["reference_pair_f1"] is not None]
    return {**v,"records":len(rows),"reference_pair_precision":ratio(a,b),"reference_pair_recall":ratio(a,d),
            "reference_pair_f1":ratio(2*a,b+d),"record_mean_reference_pair_f1":float(np.mean(f1)) if f1 else None,
            "reference_majority_purity":ratio(v["majority_reference_members"],v["matched_reference_beats"]),
            "review_unit_compression_upper_bound":ratio(v["input_beats"],v["review_units"]),
            "repeated_template_coverage":ratio(v["beats_in_repeated_templates"],v["input_beats"])}
