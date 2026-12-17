"""Frozen H3 long-record research: validation-only guard, sparse and dense replay.

No new training or private run IDs in source. All evidence remains in Drive.
"""
import argparse
import hashlib
import os
import platform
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


def dense_reference(samples, symbols, length):
    positions=[int(a) for a in samples];symbols=list(symbols)
    if len(positions)!=len(symbols) or positions!=sorted(positions) or any(not 0<=a<length for a in positions):
        raise ValueError("Invalid INCART reference coordinates")
    # Only explicit rhythm change/note markers ignored. Unrecognized or quality
    # annotations fail closed rather than claiming a fully scored negative extent.
    unknown=set(symbols)-set(MITDB_MAP)-{"+",'"'}
    if unknown:raise ValueError("Unsupported dense-reference symbols: "+str(sorted(unknown)))
    ref=[a for a,s in zip(positions,symbols,strict=True) if s in MITDB_MAP]
    if not ref or len(ref)!=len(set(ref)):raise ValueError("Invalid dense beat reference")
    return ref,dict(Counter(symbols))


def run_incart(out,cfg,batch_cfg,policy,selection,predict,wfdb):
    ext=cfg["external"];fs=ext["native_fs"];records=ext["records"]
    if (ext["dataset"],ext["version"],ext["pn_dir"],ext["annotation"],fs,ext["lead"])!=(
        "incartdb","1.0.0","incartdb/1.0.0","atr",257,"II") or records!=[f"I{i:02d}" for i in range(1,76,4)]:
        raise ValueError("Unexpected fixed INCART source")
    index=[];rows=[];files=[];tolerances=cfg["dense_tolerance_ms"]
    for rid in records:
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
        ref,symbols=dense_reference(ann.sample,ann.symbol,len(x))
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
        scores=dense_scores(ref,centers,fs,tolerances)
        f=f"incart_record_{rid}.json"
        write_json(out/f,dict(record_id=rid,source_fs_hz=fs,source_samples=len(x),source_lead=rec.sig_name[0],
                             source_unit=rec.units[0],unit="mV",signal_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                             raw_annotations=[dict(sample=int(a),symbol=s) for a,s in zip(ann.sample,ann.symbol,strict=True)],
                             reference_centers=ref,reference_symbol_counts=symbols,observed_anchor_samples=anchors.tolist(),
                             raw_candidates=candidates,guard=d,primary_centers=centers,scores=scores,
                             requires_review=True,auto_confirm_allowed=False))
        files.append(f);index.append(dict(record_id=rid,artifact=f,sha256=hash_file(out/f)))
        rows.append(dict(record_id=rid,source_samples=len(x),reference_count=len(ref),scores=scores,
                         primary_qrs=d["primary_qrs"],review_only_qrs=d["review_only_qrs"]))
        write_json(out/"incart_index.json",dict(expected_records=records,records=index))
        summary={k:{str(t):pool_scores([r["scores"][k][str(t)] for r in rows]) for t in tolerances}
                 for k in centers}
        write_json(out/"incart_evaluation.json",dict(source=ext,records=rows,summary=summary,
                   source_hours=sum(r["source_samples"] for r in rows)/fs/3600,
                   record_level_only=True,external_used_for_selection=False,complete=len(rows)==len(records)))
        print("INCART completed",rid,"F1 (50ms)",{k:round(v["50"]["f1"],4) if v["50"]["f1"] is not None else None for k,v in scores.items()},flush=True)
    return summary,files


def run(cfg,batch_cfg,measure_cfg,project,run_dir,commit):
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
        source_cfg=old["identity"]["config"];sub=prepare_arrays(signals,records,source_cfg)
        identity.update(frozen_batch_run_id=folder.name,frozen_batch_metrics_sha256=hash_file(folder/"metrics.json"),
                        source_split_sha256=source_cfg["source_split_sha256"],seed=batch_cfg["seed"])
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
        dense,artifacts=run_incart(out,cfg,batch_cfg,policy,selection,predict,wfdb)
        finish(TASKS[5],["incart_index.json","incart_evaluation.json"]+artifacts)
        files.add("task_progress.json")
        metrics=dict(status="complete",identity=identity,task_status=progress,selection=choice,
                     internal={k:internal[k] for k in ("raw","guarded")},
                     stress={k:{n:v[n] for n in ("raw","guarded")} for k,v in stress.items()},
                     qtdb_sparse=sparse,incart_dense=dense,artifact_sha256={f:hash_file(out/f) for f in sorted(files)},
                     limitations=["Frozen decoder comparison, not new training", "LUDB test and QTDB already exposed",
                                  "QTDB unmarked candidates are unknown, not false positives",
                                  "INCART annotations reflect all 12 leads and timing may be imperfect; record-level comparison, subject independence unverified",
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
    a=parser.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.batch_config),read(a.measure_config),a.project,a.run_dir,commit)


if __name__=="__main__":main()
