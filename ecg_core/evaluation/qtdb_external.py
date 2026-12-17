"""Sparse QTDB external waveform landmark evaluation; no specificity from unmarked time."""
import hashlib
from collections import Counter
from statistics import mean

import numpy as np
from scipy.signal import resample_poly

from ecg_core.data.butqdb import retry, write_json, hash_file
from ecg_core.data.contracts import to_mv
from ecg_core.data.labels import MITDB_MAP
from ecg_core.evaluation.delineation_v2 import input_channels, decode_record
from ecg_core.evaluation.qrs import detect_xqrs, match_beats


def parse_manual(samples, symbols, length):
    """Accept explicit P/t and supported QRS fiducials; retain partial boundaries.

    A parenthesis is used only if immediately adjacent in the raw stream and
    coordinate ordered. A missing T onset is never inferred. U and unknown
    symbols remain in raw audit and do not become background labels.
    """
    samples = [int(x) for x in samples]
    symbols = [str(s) for s in symbols]
    if (len(samples)!=len(symbols) or samples!=sorted(samples)
            or any(not 0<=x<length for x in samples)):
        raise ValueError("Invalid QTDB annotation stream")
    raw=[dict(sample=x,symbol=s) for x,s in zip(samples,symbols)]
    waves=[];used=set();seen=set();duplicates=[]
    for i,s in enumerate(symbols):
        name="P" if s=="p" else "T" if s=="t" else "QRS" if s in MITDB_MAP else None
        if name is None:continue
        key=(name,samples[i])
        if key in seen:
            duplicates.append(i);continue
        seen.add(key)
        a=i-1 if i>0 and symbols[i-1]=="(" and samples[i-1]<=samples[i] else None
        b=i+1 if i+1<len(samples) and symbols[i+1]==")" and samples[i+1]>=samples[i] else None
        if a in used:a=None
        if b in used:b=None
        idx=[j for j in (a,i,b) if j is not None];used.update(idx)
        waves.append(dict(wave=name,peak_sample=samples[i],
                          onset_sample=samples[a] if a is not None else None,
                          offset_sample=samples[b] if b is not None else None,raw_indices=idx,
                          source_symbol=s))
    return dict(raw=raw,waves=waves,unparsed_indices=[i for i in range(len(raw)) if i not in used],
                duplicate_peak_indices=duplicates,raw_symbol_counts=dict(Counter(symbols)))


def window_starts(length, size, hop):
    if not 0<hop<=size<=length:raise ValueError("Invalid continuous window geometry")
    starts=list(range(0,length-size+1,hop))
    if starts[-1]!=length-size:starts.append(length-size)
    return starts


def continuous_probs(signal, anchors, model_channels, predict, cfg):
    """Fixed full-record overlapping-window inference, uniform probability blend."""
    size=cfg["source_samples"];batch=cfg["batch_size"];hop=cfg["external"]["hop_samples_at_500hz"]
    starts=window_starts(len(signal),size,hop)
    accum=np.zeros((6,len(signal)),dtype=np.float32);weight=np.zeros(len(signal),dtype=np.float32)
    for i in range(0,len(starts),batch):
        ss=starts[i:i+batch]
        xx=np.stack([input_channels(signal[a:a+size],anchors[(anchors>=a)&(anchors<a+size)]-a,
                                    cfg["anchor_radius_samples"])[:model_channels] for a in ss])
        pp=predict(xx)
        if pp.shape!=(len(ss),6,size) or not np.isfinite(pp).all():raise ValueError("Invalid model probabilities")
        for a,p in zip(ss,pp,strict=True):
            accum[:,a:a+size]+=p;weight[a:a+size]+=1
    if (weight==0).any():raise ValueError("Incomplete continuous coverage")
    return accum/weight


def native_candidates(waves, length):
    """Map exactly 2x work rate to native 250 Hz; retain work coordinates."""
    out=[]
    for w in waves:
        a,p,b=(min(length-1,(w[k]+1)//2) for k in ("onset_sample","peak_sample","offset_sample"))
        if not 0<=a<=p<=b<length or a==b:
            continue
        out.append(dict(w,work_samples_500hz={k:w[k] for k in ("onset_sample","peak_sample","offset_sample")},
                        onset_sample=a,peak_sample=p,offset_sample=b,end_sample_exclusive=b+1))
    return out


def sparse_raw():
    return {w:dict(annotated_peaks=0,annotation_available_onset=0,annotation_available_offset=0,
                   matched_peaks=0,candidates_total=0,unmatched_candidates_unknown=0,
                   errors={"peak":[],"onset":[],"offset":[]}) for w in ("P","QRS","T")}


def sparse_eval(refs,pred,fs,tolerance):
    out=sparse_raw()
    for name,v in out.items():
        r=[w for w in refs if w["wave"]==name];p=[w for w in pred if w["wave"]==name]
        # After remapping, distinct candidate runs may share the same peak sample:
        # deterministic first candidate evidence per native peak, total still counted.
        rm={w["peak_sample"]:w for w in r};pm={}
        for w in p:pm.setdefault(w["peak_sample"],w)
        if len(rm)!=len(r):raise ValueError("Duplicate reference peak")
        pairs=match_beats(list(rm),list(pm),fs,tolerance).pairs
        v.update(annotated_peaks=len(r),annotation_available_onset=sum(w["onset_sample"] is not None for w in r),
                 annotation_available_offset=sum(w["offset_sample"] is not None for w in r),
                 matched_peaks=len(pairs),candidates_total=len(p),unmatched_candidates_unknown=len(p)-len(pairs))
        for a,b in pairs:
            for k in ("peak","onset","offset"):
                field=k+"_sample"
                if rm[a][field] is not None:
                    v["errors"][k].append((pm[b][field]-rm[a][field])*1000/fs)
    return out


def sparse_add(dst,src):
    for name,v in dst.items():
        for k in v:
            if k=="errors":
                for field in v[k]:v[k][field].extend(src[name][k][field])
            else:v[k]+=src[name][k]


def sparse_summary(raw):
    out={}
    for name,v in raw.items():
        n=v["annotated_peaks"]
        out[name]={**{k:x for k,x in v.items() if k!="errors"},
                   "annotated_peak_recall":v["matched_peaks"]/n if n else None,
                   "conditional_error_ms":{k:dict(n=len(x),mae=mean(map(abs,x)) if x else None,
                                                  bias=mean(x) if x else None) for k,x in v["errors"].items()}}
    return out


def run_external(out,cfg,methods,wfdb,predict_factory):
    ext=cfg["external"]
    if (ext["dataset"],ext["version"],ext["pn_dir"],ext["annotation"],ext["lead_index"],ext["source_fs_hz"])!=(
            "qtdb","1.0.0","qtdb/1.0.0","q1c",0,250):
        raise ValueError("Unexpected external source")
    records=[(group,r) for group,ids in ext["records_by_source"].items() for r in ids]
    if len(records)!=29 or len({r for _,r in records})!=29:raise ValueError("Unexpected fixed external list")
    totals={name:sparse_raw() for name in methods}
    audit=[];predictions=[];rows=[]
    for group,rid in records:
        print("QTDB external:",rid,flush=True)
        rec=retry(lambda:wfdb.rdrecord(rid,pn_dir=ext["pn_dir"],channels=[ext["lead_index"]],physical=True))
        ann=retry(lambda:wfdb.rdann(rid,ext["annotation"],pn_dir=ext["pn_dir"]))
        if rec.fs!=250 or rec.p_signal.ndim!=2 or rec.p_signal.shape[1]!=1:raise ValueError(f"Unexpected QTDB metadata: {rid}")
        x=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
        if not np.isfinite(x).all() or len(x)<cfg["source_samples"]:raise ValueError(f"Invalid external signal: {rid}")
        manual=parse_manual(ann.sample,ann.symbol,len(x))
        if not manual["waves"] or not any(w["wave"]=="QRS" for w in manual["waves"]):
            raise ValueError(f"No supported annotated external QRS: {rid}")
        anchors=detect_xqrs(x,250)
        work=resample_poly(x,2,1).astype(np.float32);aa=np.asarray(anchors,dtype=np.int64)*2
        audit.append(dict(record_id=rid,source_database_group=group,source_lead=rec.sig_name[0],
                          source_unit=rec.units[0],unit="mV",source_fs_hz=250,source_samples=len(x),
                          signal_sha256=hashlib.sha256(x.tobytes()).hexdigest(),observed_anchor_samples=anchors.tolist(),
                          manual=manual,reference_scope="sparse combined-two-lead manual fiducials; channel 0 inference"))
        pred_by={};report_by={}
        for name,meta in methods.items():
            prob=continuous_probs(work,aa,meta["channels"],predict_factory(name),cfg)
            candidates,decode_counts=decode_record(prob,aa,meta["threshold"],meta["mode"],cfg)
            native=native_candidates(candidates,len(x))
            scored=sparse_eval(manual["waves"],native,250,ext["peak_tolerance_ms"])
            sparse_add(totals[name],scored)
            pred_by[name]=dict(candidates=native,decoder_counts=decode_counts,dropped_after_native_mapping=len(candidates)-len(native))
            report_by[name]=sparse_summary(scored)
        # Avoid rewriting all full-record candidate lists for each subsequent record.
        if not rid.isalnum():raise ValueError("Invalid external record ID")
        filename=f"external_record_{rid}.json"
        write_json(out/filename,dict(record_id=rid,methods=pred_by,requires_review=True,auto_confirm_allowed=False))
        predictions.append(dict(record_id=rid,artifact=filename,sha256=hash_file(out/filename),
                                candidate_counts={name:len(v["candidates"]) for name,v in pred_by.items()}))
        rows.append(dict(record_id=rid,source_database_group=group,methods=report_by))
        # Persist completed record indexes and compact audits atomically after each record.
        write_json(out/"external_audit.json",dict(source=ext,records=audit,expected_records=len(records)))
        write_json(out/"external_predictions.json",dict(records=predictions,requires_review=True,auto_confirm_allowed=False))
        write_json(out/"external_evaluation.json",dict(records=rows,summary={k:sparse_summary(v) for k,v in totals.items()},
                                                       sparse_reference=True,external_used_for_selection=False))
    return dict(records=len(audit),source_hours=sum(r["source_samples"]/250/3600 for r in audit),
                record_artifacts=[v["artifact"] for v in predictions],
                summary={k:sparse_summary(v) for k,v in totals.items()})
