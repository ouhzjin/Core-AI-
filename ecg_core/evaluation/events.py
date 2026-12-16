"""Native-coordinate AF candidate decoding and interval/event scoring: research only."""
from collections import Counter
from numbers import Integral
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

METHODS=("rr_logistic","waveform","fusion")
KNOWN={"(N":0,"(AFIB":1}
COUNT_KEYS=("tp_samples","fp_samples","fn_other_samples","tn_samples",
            "af_unavailable_samples","other_unavailable_samples","unsupported_reference_samples",
            "unsupported_candidate_af_samples","unsupported_unavailable_samples",
            "event_tp","event_fp","event_fn","reference_events","predicted_scored_events",
            "ref_censored_events","pred_censored_events","candidate_events","onset_count","offset_count",
            "onset_abs_error_samples","offset_abs_error_samples","onset_signed_error_samples","offset_signed_error_samples")


def excerpt_ranges(length, fs=250, seconds=3600, hop_seconds=15):
    """Three fixed aligned prefix/middle/suffix excerpts, without reference labels."""
    width,hop=fs*seconds,fs*hop_seconds
    if length<3*width or width%hop:
        raise ValueError("Record too short for three nonoverlapping excerpts")
    end=((length-width)//hop)*hop
    mid=((length-width)//(2*hop))*hop
    ranges=[(0,width),(mid,mid+width),(end,end+width)]
    if any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])) or ranges[-1][1]>length:
        raise ValueError("Excerpt overlap/range error")
    return ranges


def window_starts(start,end,window,hop):
    if not (0<=start<end and window==2*hop and (end-start)%hop==0 and end-start>=window):
        raise ValueError("Invalid window grid")
    return list(range(start,end-window+1,hop))


def fuse_tiles(windows,start,end,window,hop):
    """Equal-weight posterior averaging on nonoverlapping tiles.
    Conservative method-level abstention if any covering window is unavailable.
    Excerpt-edge tiles have one covering window and are flagged by evidence count.
    """
    starts=window_starts(start,end,window,hop)
    if [r["start_sample"] for r in windows]!=starts:
        raise ValueError("Window grid mismatch")
    tiles=[]
    for i,pos in enumerate(range(start,end,hop)):
        cover=[j for j in (i-1,i) if 0<=j<len(starts)]
        if not cover:
            raise ValueError("Tile without covering window")
        ps={}
        for method in METHODS:
            vals=[windows[j]["afib_probability"][method] for j in cover]
            if any(v is not None and (not math.isfinite(v) or not 0<=v<=1) for v in vals):
                raise ValueError("Invalid posterior")
            ps[method]=None if any(v is None for v in vals) else float(np.mean(vals))
        tiles.append({"start_sample":pos,"end_sample":pos+hop,"covering_window_indices":cover,"afib_probability":ps})
    return tiles


def decode_states(probabilities,rule):
    """Hysteresis by consecutive entry tiles, immediate exit, no bridging unavailable.
    Pending entry tiles stay negative until enough positives occur, then are backdated.
    """
    enter,exit_,n=rule["enter"],rule["exit"],rule["min_on_tiles"]
    if not (0<=exit_<=enter<=1 and isinstance(n,Integral) and n>=1):
        raise ValueError("Invalid decoder config")
    state=[]; pending=[]; active=False
    for i,p in enumerate(probabilities):
        if p is None:
            state.append(None);active=False;pending=[]
            continue
        if not math.isfinite(p) or not 0<=p<=1:
            raise ValueError("Invalid tile probability")
        if active:
            active=p>=exit_
            state.append(int(active))
        else:
            state.append(0)
            if p>=enter:
                pending.append(i)
                if len(pending)>=n:
                    for j in pending:state[j]=1
                    active=True;pending=[]
            else:
                pending=[]
    return state


def candidate_events(tiles,states):
    if len(tiles)!=len(states) or any(v not in (None,0,1) for v in states):
        raise ValueError("State count or value mismatch")
    if not tiles or any(r["end_sample"]<=r["start_sample"] for r in tiles) or any(a["end_sample"]!=b["start_sample"] for a,b in zip(tiles,tiles[1:])):
        raise ValueError("Noncontiguous tile range")
    events=[]
    i=0
    while i<len(states):
        if states[i]!=1:
            i+=1;continue
        j=i+1
        while j<len(states) and states[j]==1:j+=1
        events.append({"start_sample":tiles[i]["start_sample"],"end_sample":tiles[j-1]["end_sample"],
            "tile_start_index":i,"tile_end_index_exclusive":j,
            "onset_censored":i==0 or states[i-1] is None,
            "offset_censored":j==len(states) or states[j] is None,
            "event_type":"AFIB_CANDIDATE","requires_review":True})
        i=j
    return events


def clipped_reference(intervals,start,end):
    """Preserve exact source boundaries, merge only adjacent identical tokens."""
    result=[]
    for a,b,t in intervals:
        s,e=max(start,a),min(end,b)
        if s>=e:continue
        if result and result[-1][1]==s and result[-1][2]==t:
            result[-1]=(result[-1][0],e,t)
        else:result.append((s,e,t))
    if not result or result[0][0]!=start or result[-1][1]!=end or any(a[1]!=b[0] for a,b in zip(result,result[1:])):
        raise ValueError("Reference does not cover excerpt")
    return result


def known_domains(ref):
    domains=[]
    for a,b,t in ref:
        if t not in KNOWN:continue
        if domains and domains[-1][1]==a:domains[-1]=(domains[-1][0],b)
        else:domains.append((a,b))
    return domains


def reference_events(ref):
    out=[]
    for i,(a,b,t) in enumerate(ref):
        if t!="(AFIB":continue
        out.append({"start_sample":a,"end_sample":b,
            "onset_censored":i==0 or ref[i-1][2] not in KNOWN,
            "offset_censored":i+1==len(ref) or ref[i+1][2] not in KNOWN})
    return out


def clip_predictions(events,domains):
    out=[]
    for i,p in enumerate(events):
        for a,b in domains:
            s,e=max(a,p["start_sample"]),min(b,p["end_sample"])
            if s>=e:continue
            out.append({"start_sample":s,"end_sample":e,
                        "candidate_index":i,
                        "onset_censored":p["onset_censored"] or s==a,
                        "offset_censored":p["offset_censored"] or e==b})
    return out


def match_events(ref,pred,min_iou=.5):
    """Maximize passing-match count then total IoU, one-to-one."""
    if not 0<min_iou<=1:raise ValueError("Invalid IoU threshold")
    if not ref or not pred:return []
    iou=np.zeros((len(ref),len(pred)))
    for i,r in enumerate(ref):
        for j,p in enumerate(pred):
            inter=max(0,min(r["end_sample"],p["end_sample"])-max(r["start_sample"],p["start_sample"]))
            union=max(r["end_sample"],p["end_sample"])-min(r["start_sample"],p["start_sample"])
            if union<=0:raise ValueError("Invalid event")
            iou[i,j]=inter/union
    ok=iou>=min_iou
    weight=np.where(ok,1+iou/(max(iou.shape)+1),0.)
    a,b=linear_sum_assignment(-weight)
    matches=[]
    for i,j in zip(a,b):
        if not ok[i,j]:continue
        r,p=ref[i],pred[j]
        onset=None if r["onset_censored"] or p["onset_censored"] else p["start_sample"]-r["start_sample"]
        offset=None if r["offset_censored"] or p["offset_censored"] else p["end_sample"]-r["end_sample"]
        matches.append({"reference_index":int(i),"scored_prediction_index":int(j),"iou":float(iou[i,j]),
                        "onset_error_samples":onset,"offset_error_samples":offset})
    return matches


def score_excerpt(tiles,states,source_intervals,min_iou=.5):
    """Reference used here only, after label-free decode.
    Missing signal is unavailable, not a normal label. Conservative AF sensitivity/F1
    count AF-unavailable as not detected, while reporting conditional metrics too.
    """
    events=candidate_events(tiles,states)
    ref=clipped_reference(source_intervals,tiles[0]["start_sample"],tiles[-1]["end_sample"])
    c=Counter({k:0 for k in COUNT_KEYS})
    j=0
    for tile,p in zip(tiles,states):
        s,e=tile["start_sample"],tile["end_sample"]
        while j<len(ref) and ref[j][1]<=s:j+=1
        k=j
        while k<len(ref) and ref[k][0]<e:
            a,b,t=ref[k]; n=min(e,b)-max(s,a)
            if n>0:
                label=KNOWN.get(t)
                if label is None:
                    c["unsupported_reference_samples"]+=n
                    if p==1:c["unsupported_candidate_af_samples"]+=n
                    if p is None:c["unsupported_unavailable_samples"]+=n
                elif p is None:c["af_unavailable_samples" if label==1 else "other_unavailable_samples"]+=n
                elif label==1:c["tp_samples" if p==1 else "fn_other_samples"]+=n
                else:c["fp_samples" if p==1 else "tn_samples"]+=n
            k+=1
    if sum(c[k] for k in COUNT_KEYS[:7])!=tiles[-1]["end_sample"]-tiles[0]["start_sample"]:
        raise ValueError("Reference duration conservation failure")
    actual=reference_events(ref); pred=clip_predictions(events,known_domains(ref))
    matches=match_events(actual,pred,min_iou)
    c.update(event_tp=len(matches),event_fp=len(pred)-len(matches),event_fn=len(actual)-len(matches),
             reference_events=len(actual),predicted_scored_events=len(pred),candidate_events=len(events),
             ref_censored_events=sum(v["onset_censored"] or v["offset_censored"] for v in actual),
             pred_censored_events=sum(v["onset_censored"] or v["offset_censored"] for v in pred))
    for m in matches:
        for edge in ("onset","offset"):
            err=m[edge+"_error_samples"]
            if err is not None:
                c[edge+"_count"]+=1;c[edge+"_abs_error_samples"]+=abs(err);c[edge+"_signed_error_samples"]+=err
    return {"counts":dict(c),"candidate_events":events,"reference_events":actual,
            "scored_prediction_fragments":pred,"matches":matches}


def summarize(counts,fs=250):
    c={k:int(counts.get(k,0)) for k in COUNT_KEYS}
    tp,fp,fn,tn,au,nu=(c[k] for k in COUNT_KEYS[:6])
    etp,efp,efn=(c[k] for k in ("event_tp","event_fp","event_fn"))
    div=lambda x,y:x/y if y else None
    known=tp+fp+fn+tn+au+nu
    out={"counts":c,"known_reference_seconds":known/fs,"all_excerpt_seconds":(known+c["unsupported_reference_samples"])/fs,
          "known_coverage":div(tp+fp+fn+tn,known),"af_sensitivity_including_unavailable":div(tp,tp+fn+au),
          "af_sensitivity_when_available":div(tp,tp+fn),"other_specificity_when_available":div(tn,tn+fp),
          "other_correct_fraction_including_unavailable":div(tn,tn+fp+nu),"af_precision":div(tp,tp+fp),
          "af_time_f1_including_unavailable":div(2*tp,2*tp+fp+fn+au),
          "af_time_f1_when_available":div(2*tp,2*tp+fp+fn),
          "reference_af_seconds":(tp+fn+au)/fs,"scored_candidate_af_seconds":(tp+fp)/fs,
          "unsupported_candidate_af_seconds":c["unsupported_candidate_af_samples"]/fs,
          "event_sensitivity":div(etp,etp+efn),"event_precision":div(etp,etp+efp),
          "event_f1":div(2*etp,2*etp+efp+efn)}
    for edge in ("onset","offset"):
        out[edge+"_mae_seconds"]=div(c[edge+"_abs_error_samples"]/fs,c[edge+"_count"])
        out[edge+"_bias_seconds"]=div(c[edge+"_signed_error_samples"]/fs,c[edge+"_count"])
    return out


def aggregate(results,fs=250):
    c=Counter()
    for r in results:c.update(r["counts"])
    return summarize(c,fs)


def select_rule(validation_reports,rules):
    """Max conservative time F1, then event F1, earlier config order on ties."""
    if set(validation_reports)!={r["id"] for r in rules}:raise ValueError("Rule report mismatch")
    def key(rule):
        r=validation_reports[rule["id"]]
        a,b=r["af_time_f1_including_unavailable"],r["event_f1"]
        return (-1 if a is None else a,-1 if b is None else b)
    return max(rules,key=key)
