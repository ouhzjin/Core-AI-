"""Frozen H2/H3 -> H4 -> H8 -> research statistics on the same INCART time axis."""
import argparse
import hashlib
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import resample_poly, find_peaks

from ecg_core.data.beat import rr_features
from ecg_core.data.butqdb import hash_file, retry, write_json
from ecg_core.data.contracts import to_mv, SampleMap
from ecg_core.data.labels import BEAT_CLASSES, MITDB_MAP
from ecg_core.evaluation.beat import summarize_counts, classification_metrics
from ecg_core.evaluation.qrs import match_beats, summarize
from ecg_core.evaluation.qrs_guard import pool_scores
from ecg_core.evaluation.patterns import (make_stream,detect_patterns,match_pattern_events,score_events,
                                          summarize as summarize_patterns)
from ecg_core.training.h3_batch import read,utc
from ecg_core.training.qrs import infer_record
from ecg_core.training.beat import infer
from scripts.workbench import verify_run,valid_name

TASKS=("01_frozen_chain","02_long_cascade","03_pattern_and_statistics_summary","04_standardized_review_output")
METHODS=("xqrs","h2_neural","h3_guarded")
K=len(BEAT_CLASSES)
H3_REQUIRED=("task_progress.json","source_verification.json","selection.json","internal_evaluation.json",
             "noise_stress.json","qtdb_replay.json","incart_evaluation.json","incart_index.json")


def native_points(positions,length):
    p=np.asarray(positions,dtype=np.int64)
    if p.ndim!=1 or np.any(np.diff(p)<=0) or np.any(p<0) or np.any(p>=length):
        raise ValueError("Invalid native heart beat coordinates")
    return p


def decode_h2_native(prob,threshold,refractory_ms,length,fs=257,work_fs=250):
    p=np.asarray(prob,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid H2 probability")
    peaks,_=find_peaks(np.pad(p,(1,1),constant_values=-1),height=threshold,
                       distance=max(1,round(work_fs*refractory_ms/1000)))
    mapper=SampleMap(fs,work_fs)
    mapped=[mapper.target_to_source(int(j-1)) for j in peaks]
    return sorted(set(v for v in mapped if 0<=v<length))


def crop_features(work,positions,length,fs,h4_cfg):
    """Fixed H4 crop and RR feature semantics with actual native rate."""
    p=native_points(positions,length);w=np.asarray(work,dtype=np.float32)
    if w.ndim!=1 or not np.isfinite(w).all():raise ValueError("Invalid work signal")
    mapper=SampleMap(fs,250);pre=h4_cfg["pre_samples"];post=h4_cfg["post_samples"]
    features=rr_features(p,np.ones(length,dtype=bool),h4_cfg["rr_context_intervals"],source_fs=fs)
    crops=[];rr=[];indices=[]
    for i,a in enumerate(p):
        j=mapper.source_to_target(int(a))
        if j-pre<0 or j+post>len(w):continue
        crops.append(w[j-pre:j+post]);rr.append(features[i]);indices.append(i)
    return (np.asarray(crops,dtype=np.float32).reshape(-1,pre+post),
            np.asarray(rr,dtype=np.float32).reshape(-1,features.shape[1]),indices)


def classify_centers(work,points,length,fs,h4_cfg,predict):
    positions=native_points(points,length)
    x,rr,indices=crop_features(work,positions,length,fs,h4_cfg)
    p=predict(x,rr)
    if p.shape!=(len(indices),K) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or (len(p) and not np.allclose(p.sum(axis=1),1,atol=1e-5)):
        raise ValueError("Invalid H4 probability array")
    rows=[dict(source_sample=int(a),class_label=None,class_probabilities=None,reason="incomplete_crop",
               requires_review=True,auto_confirm_allowed=False) for a in positions]
    for i,v in zip(indices,p,strict=True):
        rows[i].update(class_label=BEAT_CLASSES[int(v.argmax())],class_probabilities=v.tolist(),reason=None)
    return rows


def score_cascade(ref_labels,rows,fs,tolerance,active):
    """Time match exactly once; missing class remains unavailable, not N/U."""
    pred={r["source_sample"]:r["class_label"] for r in rows}
    if len(pred)!=len(rows):raise ValueError("Duplicate prediction")
    loc=match_beats(ref_labels,pred,fs,tolerance)
    tp=np.zeros(K,dtype=np.int64);fp=tp.copy();fn=tp.copy();cm=np.zeros((K,K),dtype=np.int64)
    matched_unclassified=unmatched_unclassified=0
    for a,b in loc.pairs:
        j=BEAT_CLASSES.index(ref_labels[a]);label=pred[b]
        if label is None:fn[j]+=1;matched_unclassified+=1;continue
        k=BEAT_CLASSES.index(label)
        if not active[k]:raise ValueError("Inactive H4 class prediction")
        cm[j,k]+=1
        if j==k:tp[j]+=1
        else:fn[j]+=1;fp[k]+=1
    for a in loc.misses:fn[BEAT_CLASSES.index(ref_labels[a])]+=1
    for b in loc.false_detections:
        label=pred[b]
        if label is None:unmatched_unclassified+=1
        else:fp[BEAT_CLASSES.index(label)]+=1
    return dict(location=summarize(loc,fs),tp=tp.tolist(),fp=fp.tolist(),fn=fn.tolist(),
                matched_class_confusion=cm.tolist(),matched_unclassified=matched_unclassified,
                unmatched_unclassified=unmatched_unclassified,unclassified=sum(v is None for v in pred.values()),
                class_scores=summarize_counts(tp,fp,fn,active)),{b:a for a,b in loc.pairs}


def coarse_stats(ref_labels,rows,fs):
    ref=Counter(ref_labels.values());pred=Counter(r["class_label"] for r in rows if r["class_label"] is not None)
    n=len(rows);classified=sum(pred.values());rr=np.diff([r["source_sample"] for r in rows])/fs
    return dict(reference_beats=len(ref_labels),observed_centers=n,classified_centers=classified,
                unavailable_centers=n-classified,by_class={c:dict(reference=ref[c],observed=pred[c],
                    count_difference=pred[c]-ref[c],observed_fraction=pred[c]/classified if classified else None)
                    for c in BEAT_CLASSES},observed_rr_pair_count=len(rr),
                observed_rr_median_s=float(np.median(rr)) if len(rr) else None,
                clinical_burden=False)


def record_patterns(ref_labels,rows,mapping,length,cfg):
    valid=np.ones(length,dtype=bool);rule=cfg["pattern_rule"]
    truth=make_stream(np.array(sorted(ref_labels),dtype=np.int64),valid,{a:(c,1.) for a,c in ref_labels.items()})
    ref=detect_patterns(truth,valid,rule)
    pos=np.array([r["source_sample"] for r in rows],dtype=np.int64)
    classes={r["source_sample"]:(r["class_label"],max(r["class_probabilities"]) if r["class_probabilities"] is not None else None) for r in rows}
    gated={}
    for t in cfg["pattern_score_gates"]:
        stream=make_stream(pos,valid,classes,t)
        ev=detect_patterns(stream,valid,rule)
        matches=match_pattern_events(ref,ev,mapping,"exact_evidence")
        gated[str(t)]=dict(candidates=ev,reference_proxy=ref,exact_matches=matches,
                            counts=score_events(ref,ev,matches),usable_centers=sum(r["pattern_state"] is not None for r in stream),
                            clinical_confirmation=False)
    return gated


def aggregate(rows,active):
    out={}
    for name in METHODS+("oracle",):
        r=[v["methods"][name] for v in rows];s=[x["scores"] for x in r]
        tp=np.sum([x["tp"] for x in s],axis=0);fp=np.sum([x["fp"] for x in s],axis=0);fn=np.sum([x["fn"] for x in s],axis=0)
        item=dict(location=pool_scores([x["location"] for x in s]),classification=summarize_counts(tp,fp,fn,active),
                  matched_class_confusion=np.sum([x["matched_class_confusion"] for x in s],axis=0).tolist(),
                  unavailable=sum(x["unclassified"] for x in s),
                  reference_beats=sum(x["statistics"]["reference_beats"] for x in r),
                  observed_centers=sum(x["statistics"]["observed_centers"] for x in r),
                  by_class_counts={c:dict(reference=sum(x["statistics"]["by_class"][c]["reference"] for x in r),
                     observed=sum(x["statistics"]["by_class"][c]["observed"] for x in r)) for c in BEAT_CLASSES})
        if name!="oracle":
            item["pattern_proxy"]={t:summarize_patterns([x["pattern_counts"][t] for x in r]) for t in r[0]["pattern_counts"]}
        out[name]=item
    return out


def load_pinned_model(torch,experiments,meta,expected_cfg,kind):
    if not valid_name(meta["run_id"]):raise ValueError("Unsafe legacy run name")
    p=experiments/meta["run_id"]
    if hash_file(p/"metrics.json")!=meta["metrics_sha256"]:raise ValueError("Legacy frozen metrics hash mismatch")
    m=read(p/"metrics.json");manifest=read(p/"run_manifest.json")
    ck=torch.load(p/"best_model.pt",map_location="cpu",weights_only=True)
    if m["status"]!="passed" or manifest["status"]!="passed" or m["config"]!=expected_cfg or ck["best_epoch"]!=m["best_epoch"]:
        raise ValueError("Legacy checkpoint epoch or config mismatch")
    if any(m.get(k)!=v or manifest.get(k)!=v for k,v in ck["identity"].items()):
        raise ValueError("Legacy checkpoint/source identity mismatch")
    if kind=="h2":
        from ecg_core.models.qrs import H2QRSNet
        if ck["threshold"]!=m["best_threshold"] or ck["refractory_ms"]!=expected_cfg["refractory_ms"]:
            raise ValueError("H2 decoder changed")
        model=H2QRSNet(expected_cfg["training"]["channels"])
    else:
        from ecg_core.models.beat import H4BeatNet
        if ck["active_train_classes"]!=m["active_train_classes"]:raise ValueError("H4 active classes changed")
        model=H4BeatNet(expected_cfg["training"]["channels"],expected_cfg["training"]["embedding_dim"])
    model.load_state_dict(ck["state_dict"]);model.eval()
    return model,m,dict(source_run=p.name,metrics_sha256=meta["metrics_sha256"],checkpoint_sha256=hash_file(p/"best_model.pt"),
                        checkpoint_identity_verified=True,original_checkpoint_hash_not_pinned=True)


def input_archive(experiments,h3_cfg):
    runs=sorted(p for p in experiments.glob("m4_h3_qrs_continue_*") if p.is_dir())
    if len(runs)!=1:raise ValueError("Exactly one completed H3 recovery run required")
    p=runs[0];s,n=verify_run(p,H3_REQUIRED)
    if s!="verified":raise ValueError("H3 recovery integrity failed: "+n)
    m=read(p/"metrics.json");idx=read(p/"incart_index.json");ev=read(p/"incart_evaluation.json")
    if m["identity"]["config"]!=h3_cfg or idx["expected_records"]!=h3_cfg["external"]["records"] or ev["source"]!=h3_cfg["external"]:
        raise ValueError("H3 source protocol mismatch")
    if not ev["complete"] or ev["scored_records"]!=len(idx["expected_records"]) or [v["record_id"] for v in idx["records"]]!=idx["expected_records"]:
        raise ValueError("Expected complete scored H3 records")
    return p,m,idx


def run(cfg,h3_cfg,h2_cfg,h4_cfg,pins,project,out,commit):
    import torch
    import wfdb
    exp=Path(project)/"experiments";out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ident=dict(config=cfg,git_commit=commit,versions=dict(python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,torch=str(torch.__version__),wfdb=str(wfdb.__version__)),auto_confirm_allowed=False)
    state=dict(status="running",identity=ident,started_utc=utc());write_json(out/"run_manifest.json",state)
    progress={s:dict(status="pending") for s in TASKS};files=set();active_task=None
    def start(t):
        nonlocal active_task
        active_task=t;progress[t]=dict(status="running",started_utc=utc());write_json(out/"task_progress.json",progress);print("CASCADE START",t,flush=True)
    def done(t,artifacts):
        files.update(artifacts);progress[t].update(status="complete",completed_utc=utc(),
             artifact_sha256={f:hash_file(out/f) for f in artifacts});write_json(out/"task_progress.json",progress);print("CASCADE DONE",t,flush=True)
    try:
        if cfg["methods"]!=list(METHODS) or cfg["source_fs_hz"]!=257 or cfg["work_fs_hz"]!=250:raise ValueError("Unexpected cascade protocol")
        torch.set_num_threads(max(1,min(cfg["cpu_threads"],os.cpu_count() or 1)));torch.use_deterministic_algorithms(True)
        start(TASKS[0])
        h3,hm,index=input_archive(exp,h3_cfg)
        h2,h2m,h2id=load_pinned_model(torch,exp,pins["runs"]["h2"],h2_cfg,"h2")
        h4,h4m,h4id=load_pinned_model(torch,exp,pins["runs"]["h4"],h4_cfg,"h4")
        active=np.array([c in h4m["active_train_classes"] for c in BEAT_CLASSES],dtype=bool)
        act=torch.as_tensor(active,dtype=torch.bool);device=torch.device("cpu")
        ident.update(h3=dict(source_run=h3.name,metrics_sha256=hash_file(h3/"metrics.json")),h2=h2id,h4=h4id,
                     record_inventory=index["expected_records"],active_classes=h4m["active_train_classes"])
        write_json(out/"source_verification.json",ident);done(TASKS[0],["source_verification.json"])
        def pred(x,rr):return infer(torch,h4,x,rr,act,h4_cfg["training"]["batch_size"],device)[0]
        start(TASKS[1]);ext=h3_cfg["external"];rows=[];record_files=[];record_index=[]
        for entry in index["records"]:
            rid=entry["record_id"];print("CASCADE RECORD",rid,f"{len(rows)+1}/{len(index['records'])}",flush=True)
            if entry["artifact"]!=f"incart_record_{rid}.json" or hash_file(h3/entry["artifact"])!=entry["sha256"]:
                raise ValueError("Archived H3 record hash mismatch")
            a=read(h3/entry["artifact"]);length=a["source_samples"];fs=a["source_fs_hz"]
            if a["record_id"]!=rid or fs!=257 or a["source_lead"].strip().upper()!="II":
                raise ValueError("Archived source identity mismatch")
            head=retry(lambda:wfdb.rdheader(rid,pn_dir=ext["pn_dir"]));li=[i for i,n in enumerate(head.sig_name) if n.strip().upper()=="II"]
            if len(li)!=1:raise ValueError("Missing fixed lead")
            rec=retry(lambda:wfdb.rdrecord(rid,pn_dir=ext["pn_dir"],channels=li,physical=True))
            if rec.fs!=fs or rec.p_signal.shape!=(length,1):raise ValueError("Waveform source changed")
            x=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
            if not np.isfinite(x).all() or hashlib.sha256(x.tobytes()).hexdigest()!=a["signal_sha256"]:
                raise ValueError("Waveform not identical to frozen H3 run")
            work=resample_poly(x,250,fs).astype(np.float32)
            raw_ref={r["sample"]:MITDB_MAP[r["symbol"]] for r in a["raw_annotations"] if 0<=r["sample"]<length and r["symbol"] in MITDB_MAP}
            if sorted(raw_ref)!=a["reference_centers"]:raise ValueError("Reference mapping mismatch")
            prob=infer_record(torch,h2,{"work":work},h2_cfg,device)
            loc=decode_h2_native(prob,h2m["best_threshold"],h2_cfg["refractory_ms"],length)
            positions=dict(xqrs=a["primary_centers"]["xqrs"],h2_neural=loc,h3_guarded=a["primary_centers"]["guarded"],oracle=sorted(raw_ref))
            detail={};summary={}
            for name,centers in positions.items():
                rr=classify_centers(work,centers,length,fs,h4_cfg,pred)
                score,mapping=score_cascade(raw_ref,rr,fs,cfg["location_tolerance_ms"],active)
                stats=coarse_stats(raw_ref,rr,fs)
                detail[name]=dict(beats=rr,scores=score,statistics=stats,reference_centered=name=="oracle")
                summary[name]=dict(scores=score,statistics=stats)
                if name!="oracle":
                    patterns=record_patterns(raw_ref,rr,mapping,length,cfg)
                    detail[name]["patterns"]=patterns
                    summary[name]["pattern_counts"]={t:v["counts"] for t,v in patterns.items()}
            f=f"cascade_record_{rid}.json"
            write_json(out/f,dict(record_id=rid,source_fs_hz=fs,source_samples=length,lead="II",unit="mV",
                h3_artifact_sha256=entry["sha256"],signal_sha256=a["signal_sha256"],methods=detail,
                reference_centered_oracle_evaluation_only=True,auto_confirm_allowed=False))
            record_files.append(f);record_index.append(dict(record_id=rid,artifact=f,sha256=hash_file(out/f)))
            rows.append(dict(record_id=rid,methods=summary))
            write_json(out/"record_index.json",dict(records=record_index,expected_records=index["expected_records"]))
            write_json(out/"record_evaluation.json",dict(records=rows,processed=len(rows),expected=len(index["records"])))
            print("CASCADE DONE RECORD",rid,{n:round(v["scores"]["location"]["f1"],4) for n,v in summary.items()},flush=True)
        done(TASKS[1],record_files+["record_index.json","record_evaluation.json"])
        start(TASKS[2]);results=aggregate(rows,active)
        write_json(out/"cascade_summary.json",dict(methods=results,observed_record_hours=len(rows)*.5,
           previously_exposed_external=True,clinical_pattern_reference=False,auto_confirm_allowed=False))
        done(TASKS[2],["cascade_summary.json"])
        start(TASKS[3])
        # Compact review bundle, no reference-centered oracle, no clinical burden, no model-confirmed events.
        review=[]
        for r,entry in zip(rows,record_index,strict=True):
            for name in METHODS:
                v=r["methods"][name]["statistics"]
                review.append(dict(record_id=r["record_id"],method=name,source_fs_hz=257,source_samples=257*1800,
                    lead="II",candidate_artifact=entry["artifact"],candidate_artifact_sha256=entry["sha256"],
                    observed_centers=v["observed_centers"],classified_centers=v["classified_centers"],
                    unavailable_centers=v["unavailable_centers"],class_counts={c:z["observed"] for c,z in v["by_class"].items()},
                    class_fractions={c:z["observed_fraction"] for c,z in v["by_class"].items()},
                    requires_review=True,auto_confirm_allowed=False))
        write_json(out/"review_index.json",dict(schema_version="0.1.0",scope="research_candidate_index",records=review,
                  learned_quality_available=False,clinical_report=False,auto_confirm_allowed=False))
        done(TASKS[3],["review_index.json"]);files.add("task_progress.json")
        metrics=dict(status="complete",identity=ident,task_status=progress,methods=results,records=len(rows),
           limitations=["INCART already exposed in H3; no new independent patient test","Frozen H2/H4 models; no new training",
             "Source reference scope not learned quality; offline RR; uncalibrated probabilities",
             "H8 proxy derived from coarse labels; no clinical confirmation, no H6/H7 AF conclusions"],
           artifact_sha256={f:hash_file(out/f) for f in sorted(files)})
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state);print("LONG_CASCADE_READY_FOR_REVIEW",out,flush=True)
        return metrics
    except Exception as exc:
        if active_task is not None:progress[active_task].update(status="failed",error=f"{type(exc).__name__}: {exc}")
        write_json(out/"task_progress.json",progress);state.update(status="failed",failed_task=active_task,error=f"{type(exc).__name__}: {exc}")
        write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","h3-config","h2-config","h4-config","pins","project","run-dir"):p.add_argument("--"+k,required=True)
    a=p.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.h3_config),read(a.h2_config),read(a.h4_config),read(a.pins),a.project,a.run_dir,commit)


if __name__=="__main__":main()
