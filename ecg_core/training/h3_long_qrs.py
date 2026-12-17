"""Frozen H3 long-record research: validation-only guard, sparse and dense replay.

No new training or private run IDs in source. All evidence remains in Drive.
"""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import resample_poly

from ecg_core.data.butqdb import hash_file, write_json, retry
from ecg_core.data.contracts import to_mv
from ecg_core.data.labels import MITDB_MAP
from ecg_core.data.ludb_training import load_source, prepare_arrays
from ecg_core.evaluation.delineation_v2 import evaluate_rows, rank_report, decode_record
from ecg_core.evaluation.interval_pilot import load_frozen
from ecg_core.evaluation.qrs import detect_xqrs
from ecg_core.evaluation.qrs_guard import guard, dense_scores, pool_scores, native_sample
from ecg_core.evaluation.qtdb_external import continuous_probs, sparse_eval, sparse_raw, sparse_add, sparse_summary
from ecg_core.training.h3_batch import read, utc, perturb, verify_measure, TASKS as BATCH_TASKS
from scripts.workbench import verify_run, valid_name

TASKS=("01_frozen_source","02_validation_guard_selection","03_internal_regression",
       "04_synthetic_stress","05_qtdb_sparse_replay","06_incart_dense_external")

REQUIRED_BATCH=("task_progress.json","data_anchor_audit.json","best_cycle_wave.pt","last_cycle_wave.pt",
                "history_cycle_wave.json","best_cycle_anchor.pt","last_cycle_anchor.pt","history_cycle_anchor.json",
                "selection.json","internal_evaluation.json","noise_stress.json","external_audit.json",
                "external_predictions.json","external_evaluation.json")


def child(experiments, name):
    if not valid_name(name):
        raise ValueError("Invalid source run name")
    return experiments/name


def frozen_batch(experiments, batch_cfg, measure_cfg):
    folders=sorted(p for p in experiments.glob("m4_h3_batch_*") if p.is_dir())
    if len(folders)!=1:
        raise ValueError("Exactly one H3_BATCH archive required; no automatic run choice")
    folder=folders[0]
    status,note=verify_run(folder,REQUIRED_BATCH)
    if status!="verified":
        raise ValueError("H3_BATCH integrity check failed: "+note)
    m=read(folder/"metrics.json");identity=m["identity"]
    if identity["config"]!=batch_cfg or set(m["task_status"])!=set(BATCH_TASKS):
        raise ValueError("Unexpected H3_BATCH configuration or tasks")
    if any(x["status"]!="complete" for x in m["task_status"].values()):
        raise ValueError("Incomplete frozen task")
    if read(folder/"task_progress.json")!=m["task_status"]:
        raise ValueError("Frozen task progress mismatch")
    selection=read(folder/"selection.json")
    if selection!=m["selection"] or selection["test_used_for_selection"] or selection["external_used_for_selection"]:
        raise ValueError("Frozen selection mismatch")
    champion=selection["champion"]
    if champion["model"] not in ("cycle_anchor","cycle_wave","v1") or champion["mode"]!="raw":
        raise ValueError("This guard requires a frozen raw champion")
    measure=verify_measure(child(experiments,batch_cfg["measure_run_id"]),batch_cfg)
    if measure["identity"]["config"]!=measure_cfg or identity["prior_wave_run_id"]!=measure_cfg["wave_run_id"]:
        raise ValueError("H3 source chain mismatch")
    wave_dir=child(experiments,identity["prior_wave_run_id"])
    old,_=load_frozen(wave_dir,measure_cfg);source_cfg=old["identity"]["config"]
    if (identity["source_run_id"]!=source_cfg["source_run_id"] or
            identity["source_split_sha256"]!=source_cfg["source_split_sha256"]):
        raise ValueError("Frozen split mismatch")
    signals,records=load_source(child(experiments,identity["source_run_id"]),source_cfg)
    return folder,m,selection,wave_dir,old,signals,records


def aligned_candidates(details, records):
    rows=details["waves"]
    if [x["record_id"] for x in rows]!=[x["record_id"] for x in records]:
        raise ValueError("Frozen prediction order mismatch")
    return [r["candidates"] for r in rows]


def guarded_rows(rows, anchors, fs, policy):
    pairs=[guard(w,a,fs,policy["tolerance_ms"],policy["rescue_score"])
           for w,a in zip(rows,anchors,strict=True)]
    return [p[0] for p in pairs],[p[1] for p in pairs]


def compare_internal(sub, raw, anchors, batch_cfg, policy):
    primary,dispositions=guarded_rows(raw,anchors,500,policy)
    rr,rd=evaluate_rows(sub,raw,batch_cfg);gr,gd=evaluate_rows(sub,primary,batch_cfg)
    return dict(raw=rr,guarded=gr,raw_details=rd,guarded_details=gd,dispositions=dispositions,
                reference_scope="frozen LUDB v1 masks; test previously exposed")


def select_guard(sub, raw, anchors, batch_cfg, cfg):
    baseline,_=evaluate_rows(sub,raw,batch_cfg)
    ref=sum(w["wave"]=="QRS" for row in sub["records"] for w in row["waves"])
    if not ref:raise ValueError("Empty QRS validation reference")
    trials=[]
    for t in cfg["anchor_tolerance_ms"]:
        for rescue in cfg["isolated_rescue_score"]:
            policy=dict(tolerance_ms=t,rescue_score=rescue)
            primary,d=guarded_rows(raw,anchors,500,policy)
            report,_=evaluate_rows(sub,primary,batch_cfg)
            n=sum(x["primary_qrs"] for x in d)
            objective=rank_report(report)-.10*max(0,n/ref-1)
            trials.append(dict(**policy,objective=objective,report=report,primary_qrs=n,
                               review_only_qrs=sum(x["review_only_qrs"] for x in d),order=len(trials)))
    winner=max(trials,key=lambda x:(x["objective"],-x["primary_qrs"],-x["order"]))
    return dict(policy={k:winner[k] for k in ("tolerance_ms","rescue_score")},trials=trials,
                raw_baseline=baseline,reference_qrs=ref,raw_qrs=sum(w["wave"]=="QRS" for row in raw for w in row),
                selection_objective="frozen wave/interval rank minus 0.10*max(0, primary QRS/reference QRS - 1); validation proxy only",
                test_used_for_selection=False,external_used_for_selection=False)


def replay_qtdb(folder, batch_cfg, policy, out):
    audit=read(folder/"external_audit.json");index=read(folder/"external_predictions.json")
    expected=[r for ids in batch_cfg["external"]["records_by_source"].values() for r in ids]
    if ([r["record_id"] for r in audit["records"]]!=expected or
            [r["record_id"] for r in index["records"]]!=expected):
        raise ValueError("Unexpected frozen QTDB inventory")
    total={k:sparse_raw() for k in ("raw","guarded","v1_fixed")};rows=[]
    for a,p in zip(audit["records"],index["records"],strict=True):
        path=child(folder,p["artifact"])
        if hash_file(path)!=p["sha256"]:raise ValueError("QTDB record hash mismatch")
        pred=read(path)
        if pred["record_id"]!=a["record_id"] or a["source_fs_hz"]!=250:
            raise ValueError("QTDB record identity mismatch")
        raw=pred["methods"]["champion"]["candidates"]
        guarded,d=guard(raw,a["observed_anchor_samples"],250,policy["tolerance_ms"],policy["rescue_score"])
        methods=dict(raw=raw,guarded=guarded,v1_fixed=pred["methods"]["v1_fixed"]["candidates"])
        scores={}
        for name,w in methods.items():
            x=sparse_eval(a["manual"]["waves"],w,250,batch_cfg["external"]["peak_tolerance_ms"])
            sparse_add(total[name],x);scores[name]=sparse_summary(x)
        # Original frozen file contains every candidate; link by candidate_index, not samples.
        rows.append(dict(record_id=a["record_id"],source_artifact=p["artifact"],source_sha256=p["sha256"],
                         scores=scores,guard=d))
        print("QTDB replay",a["record_id"],d["raw_qrs"],"->",d["primary_qrs"],flush=True)
    report=dict(records=rows,summary={k:sparse_summary(v) for k,v in total.items()},
                sparse_reference=True,external_used_for_selection=False,auto_confirm_allowed=False)
    write_json(out/"qtdb_replay.json",report)
    return report["summary"]


def audit_dense_reference(samples, symbols, length):
    """Preserve raw annotation coordinates; score only supported in-range beat points.

    Out-of-extent markers are not clipped to the signal. Stable sorting does
    not move any coordinate. Unknown in-range semantics or duplicate beat
    coordinates make the entire record unscorable, not all-negative.
    """
    positions=[int(a) for a in samples];symbols=list(symbols)
    if len(positions)!=len(symbols) or length<=0:
        raise ValueError("Malformed INCART reference arrays")
    raw=[dict(sample=a,symbol=s) for a,s in zip(positions,symbols,strict=True)]
    inside=[r for r in raw if 0<=r["sample"]<length]
    outside=[dict(index=i,**r) for i,r in enumerate(raw) if not 0<=r["sample"]<length]
    unknown=sorted({r["symbol"] for r in inside}-set(MITDB_MAP)-{"+",'"'})
    ref=sorted(r["sample"] for r in inside if r["symbol"] in MITDB_MAP)
    duplicates=sorted(a for a,n in Counter(ref).items() if n>1)
    reasons=[]
    if unknown:reasons.append("unsupported_in_range_annotation")
    if duplicates:reasons.append("duplicate_in_range_beat_coordinate")
    if not ref:reasons.append("no_supported_in_range_beat")
    audit=dict(status="unscorable" if reasons else "scored",reasons=reasons,
               raw_count=len(raw),in_range_count=len(inside),out_of_range_count=len(outside),
               out_of_range_annotations=outside,
               out_of_range_beats=sum(r["symbol"] in MITDB_MAP for r in outside),
               input_out_of_order=positions!=sorted(positions),
               unsupported_in_range_symbols=unknown,duplicate_in_range_centers=duplicates,
               source_start_sample=0,source_end_sample_exclusive=length,
               reference_policy="native_half_open_extent_v2")
    return ref,dict(Counter(symbols)),audit


def dense_reference(samples, symbols, length):
    ref,counts,audit=audit_dense_reference(samples,symbols,length)
    if audit["status"]!="scored":raise ValueError("Unscorable dense reference: "+str(audit["reasons"]))
    return ref,counts


INCART_METHODS=("champion","v1_fixed","guarded","xqrs")


def incart_summary(rows,tolerances):
    scored=[r for r in rows if r["scores"] is not None]
    return {k:{str(t):pool_scores([r["scores"][k][str(t)] for r in scored]) for t in tolerances}
            for k in INCART_METHODS}


def persist_incart(out,ext,index,rows,tolerances):
    summary=incart_summary(rows,tolerances)
    scored=[r for r in rows if r["scores"] is not None]
    write_json(out/"incart_index.json",dict(expected_records=ext["records"],records=index))
    write_json(out/"incart_evaluation.json",dict(source=ext,records=rows,summary=summary,
               source_hours=sum(r["source_samples"] for r in rows)/ext["native_fs"]/3600,
               scored_hours=sum(r["source_samples"] for r in scored)/ext["native_fs"]/3600,
               processed_records=len(rows),scored_records=len(scored),
               unscored_records=[r["record_id"] for r in rows if r["scores"] is None],
               out_of_range_annotations=sum(r["reference_audit"]["out_of_range_count"] for r in rows),
               record_level_only=True,external_used_for_selection=False,complete=len(rows)==len(ext["records"])))
    return summary


def reuse_incart_prefix(source,out,ext,policy,tolerances):
    """Recompute archived per-record guard and metrics, then copy unchanged evidence."""
    idx=read(source/"incart_index.json");evaluation=read(source/"incart_evaluation.json")
    records=ext["records"];fs=ext["native_fs"]
    entries=idx["records"];old_rows=evaluation["records"]
    ids=[r["record_id"] for r in entries]
    if (idx["expected_records"]!=records or evaluation["source"]!=ext or
            not 0<len(ids)<len(records) or ids!=records[:len(ids)] or
            [r["record_id"] for r in old_rows]!=ids or evaluation["complete"]):
        raise ValueError("Invalid partial INCART prefix")
    rows=[];index=[];files=[]
    for entry,old_row in zip(entries,old_rows,strict=True):
        rid=entry["record_id"];f=f"incart_record_{rid}.json"
        if entry["artifact"]!=f or hash_file(source/f)!=entry["sha256"]:
            raise ValueError("Partial INCART artifact hash mismatch: "+rid)
        a=read(source/f)
        if (a["record_id"]!=rid or a["source_fs_hz"]!=fs or a["source_samples"]!=fs*1800 or
                a["source_lead"].strip().upper()!=ext["lead"] or a["auto_confirm_allowed"]):
            raise ValueError("Partial record identity mismatch: "+rid)
        raw=a["raw_annotations"]
        ref,counts,ra=audit_dense_reference([r["sample"] for r in raw],[r["symbol"] for r in raw],a["source_samples"])
        if (ra["status"]!="scored" or ra["out_of_range_count"] or ra["input_out_of_order"] or
                ref!=a["reference_centers"] or counts!=a["reference_symbol_counts"]):
            raise ValueError("Prior reference scope not equivalent: "+rid)
        candidates=a["raw_candidates"];anchors=a["observed_anchor_samples"]
        selected,g=guard(candidates["champion"],anchors,fs,policy["tolerance_ms"],policy["rescue_score"])
        centers={k:[w["peak_sample"] for w in v] for k,v in {**candidates,"guarded":selected}.items()}
        centers["xqrs"]=anchors
        scores=dense_scores(ref,centers,fs,tolerances)
        row=dict(record_id=rid,source_samples=a["source_samples"],reference_count=len(ref),scores=scores,
                 primary_qrs=g["primary_qrs"],review_only_qrs=g["review_only_qrs"])
        if g!=a["guard"] or centers!=a["primary_centers"] or scores!=a["scores"] or row!=old_row:
            raise ValueError("Prior guard/metrics replay mismatch: "+rid)
        shutil.copyfile(source/f,out/f)
        if hash_file(out/f)!=entry["sha256"]:raise ValueError("Copied record hash mismatch")
        index.append(dict(entry,reused_from_prior_run=True));rows.append(dict(row,reference_audit=ra,reused_from_prior_run=True));files.append(f)
        print("INCART verified and reused",rid,flush=True)
    if incart_summary(rows,tolerances)!=evaluation["summary"]:
        raise ValueError("Prior aggregate replay mismatch")
    persist_incart(out,ext,index,rows,tolerances)
    return index,rows,files


def run_incart(out,cfg,batch_cfg,policy,selection,predict,wfdb,resume_dir=None):
    ext=cfg["external"];fs=ext["native_fs"];records=ext["records"]
    if (ext["dataset"],ext["version"],ext["pn_dir"],ext["annotation"],fs,ext["lead"])!=(
        "incartdb","1.0.0","incartdb/1.0.0","atr",257,"II") or records!=[f"I{i:02d}" for i in range(1,76,4)]:
        raise ValueError("Unexpected fixed INCART source")
    index=[];rows=[];files=[];tolerances=cfg["dense_tolerance_ms"]
    if resume_dir is not None:
        index,rows,files=reuse_incart_prefix(resume_dir,out,ext,policy,tolerances)
    for rid in records[len(index):]:
        print("INCART",rid,f"({len(index)+1}/{len(records)})",flush=True)
        header=retry(lambda:wfdb.rdheader(rid,pn_dir=ext["pn_dir"]))
        leads=[i for i,n in enumerate(header.sig_name) if n.strip().upper()=="II"]
        if len(leads)!=1 or header.fs!=fs:raise ValueError("Unexpected INCART lead or sample rate")
        rec=retry(lambda:wfdb.rdrecord(rid,pn_dir=ext["pn_dir"],channels=leads,physical=True))
        ann=retry(lambda:wfdb.rdann(rid,ext["annotation"],pn_dir=ext["pn_dir"]))
        if rec.fs!=fs or rec.sig_name[0].strip().upper()!="II" or rec.p_signal.shape!=(header.sig_len,1):
            raise ValueError("Unexpected INCART signal metadata")
        x=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
        if len(x)!=fs*1800 or not np.isfinite(x).all():raise ValueError("Unexpected INCART extent or nonfinite signal")
        ref,symbols,ra=audit_dense_reference(ann.sample,ann.symbol,len(x))
        if ra["out_of_range_count"] or ra["input_out_of_order"] or ra["status"]!="scored":
            print("INCART reference audit",rid,ra["status"],"outside",ra["out_of_range_count"],
                  "out_of_order",ra["input_out_of_order"],"reasons",ra["reasons"],flush=True)
        anchors=detect_xqrs(x,fs)
        work=resample_poly(x,500,fs).astype(np.float32)
        wa=np.array(sorted(set(native_sample(a,500,len(work),fs) for a in anchors)),dtype=np.int64)
        candidates={}
        for name,choice in (("champion",selection["champion"]),("v1_fixed",selection["frozen_baseline"])):
            channels,fn=predict(choice["model"])
            prob=continuous_probs(work,wa,channels,fn,batch_cfg)
            ww,_=decode_record(prob,wa,choice["threshold"],choice["mode"],batch_cfg)
            # Only QRS scored; preserve raw model scores and work coordinates.
            mapped=[]
            for w in ww:
                if w["wave"]!="QRS":continue
                a,p,b=(native_sample(w[k],fs,len(x)) for k in ("onset_sample","peak_sample","offset_sample"))
                mapped.append(dict(w,work_samples_500hz={k:w[k] for k in ("onset_sample","peak_sample","offset_sample")},
                                   onset_sample=a,peak_sample=p,offset_sample=b,end_sample_exclusive=b+1))
            candidates[name]=mapped
            del prob
        guarded,d=guard(candidates["champion"],anchors,fs,policy["tolerance_ms"],policy["rescue_score"])
        centers={k:[w["peak_sample"] for w in v] for k,v in {**candidates,"guarded":guarded}.items()}
        centers["xqrs"]=anchors.tolist()
        scores=dense_scores(ref,centers,fs,tolerances) if ra["status"]=="scored" else None
        f=f"incart_record_{rid}.json"
        write_json(out/f,dict(record_id=rid,source_fs_hz=fs,source_samples=len(x),source_lead=rec.sig_name[0],
                             source_unit=rec.units[0],unit="mV",signal_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                             raw_annotations=[dict(sample=int(a),symbol=s) for a,s in zip(ann.sample,ann.symbol,strict=True)],
                             reference_centers=ref,reference_symbol_counts=symbols,reference_audit=ra,observed_anchor_samples=anchors.tolist(),
                             raw_candidates=candidates,guard=d,primary_centers=centers,scores=scores,
                             requires_review=True,auto_confirm_allowed=False))
        files.append(f);index.append(dict(record_id=rid,artifact=f,sha256=hash_file(out/f)))
        rows.append(dict(record_id=rid,source_samples=len(x),reference_count=len(ref),scores=scores,
                         reference_audit=ra,primary_qrs=d["primary_qrs"],review_only_qrs=d["review_only_qrs"]))
        summary=persist_incart(out,ext,index,rows,tolerances)
        if scores is None:
            print("INCART processed but unscored",rid,ra["reasons"],flush=True)
        else:
            print("INCART completed",rid,"F1 (50ms)",{k:round(v["50"]["f1"],4) if v["50"]["f1"] is not None else None for k,v in scores.items()},flush=True)
    if not any(r["scores"] is not None for r in rows):
        raise ValueError("No scorable dense records")
    return summary,files


# The failed run must originate from the original public code release, not a
# hard-coded private Drive run or path. Only the specific fifth-task-complete
# failure profile is authorized for this recovery.
RECOVERY_SOURCE_COMMIT="355f870be8ac04279f38aed76a377c693ed1ff0aa7356593abdd4725bf52dfa1"
RECOVERY_ARTIFACTS=("source_verification.json","selection.json","internal_evaluation.json",
                    "noise_stress.json","qtdb_replay.json")


def recovery_source(experiments,cfg,identity,selection):
    folders=sorted(p for p in experiments.glob("m4_h3_long_qrs_*") if p.is_dir())
    if len(folders)!=1:raise ValueError("Recovery requires exactly one original run")
    src=folders[0];manifest=read(src/"run_manifest.json");ledger=read(src/"task_progress.json")
    prior=manifest["identity"]
    error="ValueError: Invalid INCART reference coordinates"
    if (manifest["status"]!="failed" or manifest["failed_task"]!=TASKS[5] or manifest["error"]!=error or
            prior["git_commit"]!=RECOVERY_SOURCE_COMMIT or prior["config"]!=cfg or set(ledger)!=set(TASKS) or
            ledger[TASKS[5]]["status"]!="failed" or ledger[TASKS[5]]["error"]!=error):
        raise ValueError("Original run does not match the authorized recovery profile")
    for key in ("frozen_batch_run_id","frozen_batch_metrics_sha256","source_split_sha256","seed"):
        if prior[key]!=identity[key]:raise ValueError("Recovery source chain changed: "+key)
    # Original first five tasks must each have exactly the anticipated verified artifact.
    for task,f in zip(TASKS[:5],RECOVERY_ARTIFACTS,strict=True):
        item=ledger[task]
        if item["status"]!="complete" or set(item["artifact_sha256"])!={f} or hash_file(src/f)!=item["artifact_sha256"][f]:
            raise ValueError("Recovery artifact integrity mismatch: "+f)
    sv=read(src/RECOVERY_ARTIFACTS[0])
    if (sv["identity"]!=prior or sv["frozen_champion"]!=selection["champion"] or
            sv["frozen_baseline"]!=selection["frozen_baseline"]):
        raise ValueError("Recovery frozen model identity mismatch")
    choice=read(src/"selection.json")
    if choice["test_used_for_selection"] or choice["external_used_for_selection"]:
        raise ValueError("Recovery selection was not validation-only")
    trials=choice["trials"]
    expected=[(a,b) for a in cfg["anchor_tolerance_ms"] for b in cfg["isolated_rescue_score"]]
    if [(x["tolerance_ms"],x["rescue_score"]) for x in trials]!=expected:
        raise ValueError("Recovery selection trial inventory mismatch")
    winner=max(trials,key=lambda x:(x["objective"],-x["primary_qrs"],-x["order"]))
    if choice["policy"]!={k:winner[k] for k in ("tolerance_ms","rescue_score")}:
        raise ValueError("Recovery frozen policy mismatch")
    return src,manifest,ledger,choice


def copy_recovery_tasks(src,out,ledger):
    for task,f in zip(TASKS[:5],RECOVERY_ARTIFACTS,strict=True):
        shutil.copyfile(src/f,out/f)
        if hash_file(out/f)!=ledger[task]["artifact_sha256"][f]:
            raise ValueError("Recovery copy verification failed: "+f)


def run(cfg,batch_cfg,measure_cfg,project,run_dir,commit,recover=False):
    import torch
    import wfdb
    from ecg_core.models.delineation import DelineationNet
    out=Path(run_dir);out.mkdir(parents=True,exist_ok=False)
    identity=dict(config=cfg,git_commit=commit,versions=dict(python=platform.python_version(),numpy=np.__version__,
                  scipy=scipy.__version__,torch=str(torch.__version__),wfdb=str(wfdb.__version__)),auto_confirm_allowed=False)
    state=dict(identity=identity,status="running",started_utc=utc());write_json(out/"run_manifest.json",state)
    progress={s:dict(status="pending") for s in TASKS};files=set();active=None
    def enter(task):
        nonlocal active
        active=task;progress[task]=dict(status="running",started_utc=utc())
        write_json(out/"task_progress.json",progress);print("LONG QRS START",task,flush=True)
    def finish(task,names):
        files.update(names);progress[task].update(status="complete",completed_utc=utc(),
                                               artifact_sha256={f:hash_file(out/f) for f in names})
        write_json(out/"task_progress.json",progress);print("LONG QRS DONE",task,flush=True)
    try:
        torch.set_num_threads(max(1,min(cfg["cpu_threads"],os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        enter(TASKS[0])
        folder,m,selection,wave_dir,old,signals,records=frozen_batch(Path(project)/"experiments",batch_cfg,measure_cfg)
        source_cfg=old["identity"]["config"]
        identity.update(frozen_batch_run_id=folder.name,frozen_batch_metrics_sha256=hash_file(folder/"metrics.json"),
                        source_split_sha256=source_cfg["source_split_sha256"],seed=batch_cfg["seed"])
        resume_dir=None
        if recover:
            resume_dir,original_manifest,ledger,choice=recovery_source(Path(project)/"experiments",cfg,identity,selection)
            identity.update(recovery_from_run=resume_dir.name,
                            recovery_manifest_sha256=hash_file(resume_dir/"run_manifest.json"),
                            recovery_ledger_sha256=hash_file(resume_dir/"task_progress.json"),
                            prior_runtime_versions=original_manifest["identity"]["versions"],
                            reference_policy="native_half_open_extent_v2")
            # Do not modify, rename or delete the failed archive.
            copy_recovery_tasks(resume_dir,out,ledger)
            for task,f in zip(TASKS[:5],RECOVERY_ARTIFACTS,strict=True):
                progress[task]=dict(ledger[task],reused_from_prior_run=True)
                files.add(f)
                print("LONG QRS VERIFIED & REUSED",task,flush=True)
            write_json(out/"task_progress.json",progress)
            write_json(out/"run_manifest.json",state)
            policy=choice["policy"]
            internal=read(out/"internal_evaluation.json")
            stress=read(out/"noise_stress.json")["stress"]
            sparse=read(out/"qtdb_replay.json")["summary"]
            print("Recovery: previous tasks retained, prefix will be replayed, then continue",flush=True)
        else:
            sub=prepare_arrays(signals,records,source_cfg)
            write_json(out/"source_verification.json",dict(identity=identity,verified_artifacts=len(m["artifact_sha256"]),
                       frozen_champion=selection["champion"],frozen_baseline=selection["frozen_baseline"]))
            finish(TASKS[0],["source_verification.json"])
            archive=read(folder/"internal_evaluation.json");audit=read(folder/"data_anchor_audit.json")["splits"]
            def inputs(split):
                rr=sub[split]["records"];aa=audit[split]["anchors_by_record"]
                if [a["record_id"] for a in aa]!=[r["record_id"] for r in rr]:raise ValueError("Frozen anchor order mismatch")
                return aligned_candidates(archive["details"][split]["champion"]["predictions"],rr),[a["samples"] for a in aa]
            enter(TASKS[1])
            raw,aa=inputs("validation");choice=select_guard(sub["validation"],raw,aa,batch_cfg,cfg)
            policy=choice["policy"];write_json(out/"selection.json",choice)
            print("Frozen guard policy:",policy,flush=True);finish(TASKS[1],["selection.json"])
            enter(TASKS[2])
            raw,aa=inputs("test");internal=compare_internal(sub["test"],raw,aa,batch_cfg,policy)
            write_json(out/"internal_evaluation.json",internal);finish(TASKS[2],["internal_evaluation.json"])
            enter(TASKS[3])
            stress={};saved=read(folder/"noise_stress.json")["stress"]
            for ci,condition in enumerate(("white_0p03mv","wander_0p15mv","mixed_burst")):
                rr=sub["test"]["records"]
                aa=[detect_xqrs(perturb(signals[r["row_index"]],condition,batch_cfg["seed"]+1000*ci+i),500)
                    for i,r in enumerate(rr)]
                raw=aligned_candidates(saved[condition]["champion"]["detail"],rr)
                stress[condition]=compare_internal(sub["test"],raw,aa,batch_cfg,policy)
                print("Stress completed",condition,flush=True)
            write_json(out/"noise_stress.json",dict(synthetic=True,stress=stress));finish(TASKS[3],["noise_stress.json"])
            enter(TASKS[4]);sparse=replay_qtdb(folder,batch_cfg,policy,out);finish(TASKS[4],["qtdb_replay.json"])
        enter(TASKS[5])
        models={}
        def predict(name):
            if name not in models:
                channels=2 if name=="cycle_anchor" else 1
                ck=torch.load(wave_dir/"best.pt" if name=="v1" else folder/f"best_{name}.pt",map_location="cpu",weights_only=True)
                expected=source_cfg if name=="v1" else batch_cfg
                if ck["config"]!=expected or ck["epoch"]!=(old["selection"]["best_epoch"] if name=="v1" else selection["training"][name]["best_epoch"]):
                    raise ValueError("Frozen model checkpoint mismatch")
                if name!="v1" and (ck["channels"]!=channels or ck["source_split_sha256"]!=identity["source_split_sha256"]):
                    raise ValueError("Frozen model channel/split mismatch")
                model=DelineationNet(channels);model.load_state_dict(ck["model_state"]);model.eval()
                def fn(x):
                    with torch.inference_mode():return model(torch.from_numpy(x)).sigmoid().cpu().numpy()
                models[name]=(channels,fn)
            return models[name]
        dense,artifacts=run_incart(out,cfg,batch_cfg,policy,selection,predict,wfdb,resume_dir=resume_dir)
        finish(TASKS[5],["incart_index.json","incart_evaluation.json"]+artifacts)
        files.add("task_progress.json")
        metrics=dict(status="complete",identity=identity,task_status=progress,selection=choice,
                     internal={k:internal[k] for k in ("raw","guarded")},
                     stress={k:{n:v[n] for n in ("raw","guarded")} for k,v in stress.items()},
                     qtdb_sparse=sparse,incart_dense=dense,incart_coverage={k:v for k,v in read(out/"incart_evaluation.json").items() if k in ("processed_records","scored_records","unscored_records","source_hours","scored_hours","out_of_range_annotations")},artifact_sha256={f:hash_file(out/f) for f in sorted(files)},
                     limitations=["Frozen decoder comparison, not new training", "LUDB test and QTDB already exposed",
                                  "QTDB unmarked candidates are unknown, not false positives",
                                  "INCART annotations reflect all 12 leads and timing may be imperfect; record-level comparison, subject independence unverified",
                                  "Out-of-extent annotations are archived, not clipped; unscorable in-range reference records excluded from dense denominators",
                                  "Guard may suppress true beats; unresolved evidence retained, no clinical acceptance"])
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state);print("H3_LONG_QRS_READY_FOR_REVIEW",out,flush=True)
        return metrics
    except Exception as exc:
        if active is not None:progress[active].update(status="failed",error=f"{type(exc).__name__}: {exc}")
        write_json(out/"task_progress.json",progress)
        state.update(status="failed",failed_task=active,error=f"{type(exc).__name__}: {exc}")
        write_json(out/"run_manifest.json",state);raise


def main():
    parser=argparse.ArgumentParser()
    for name in ("config","batch-config","measure-config","project","run-dir"):parser.add_argument("--"+name,required=True)
    parser.add_argument("--recover",action="store_true")
    a=parser.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.batch_config),read(a.measure_config),a.project,a.run_dir,commit,recover=a.recover)


if __name__=="__main__":main()
