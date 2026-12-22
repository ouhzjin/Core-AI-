"""M8A: fix the H2/H4 handoff before joint heads. No reserved records accessed.
All choices on the already-exposed SVDB development split. Reference labels are
used only for fitting/scoring; detector centers/features are signal-only.
"""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.data.contracts import SampleMap
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.evaluation.beat import summarize_counts
from ecg_core.evaluation.qrs import match_beats, summarize
from ecg_core.evaluation.qrs_guard import pool_scores
from ecg_core.evaluation.qrs_pilot import window_starts
from ecg_core.training.h3_batch import read, utc
from ecg_core.training.h4_context_batch import prior_archive, verify_cached_data, infer, variant_context, report, train_indices
from ecg_core.training.h4_long_upgrade import frozen_m5, weights_for, save_npz, selection_score
from ecg_core.training.long_cascade import decode_h2_native, load_pinned_model, native_points
from ecg_core.training.quality import atomic_torch_save, ckpt_model, runtime_versions
from ecg_core.training.qrs import infer_record
from ecg_core.training.svdb_transfer import (FS,LENGTH,K,FIELDS,split_inventory,features,concat,
    detected_rows,score_detected,pool_detected,audit_support)
from scripts.workbench import verify_run

VARIANTS=("detected_only","detected_replay","hybrid_replay")
DETECTORS=("native_xqrs","work_xqrs","frozen_h2","adapted_h2")
TASKS=("01_frozen_chain","02_baseline_localization","03_qrs_adaptation","04_select_detector",
       "05_observed_training_dataset","06_detected_only","07_detected_replay","08_hybrid_replay",
       "09_freeze_cascade_and_gate","10_exposed_mitdb_regression","11_review_digest")
M7_REQUIRED=("split_manifest.json","source_audit.json","svdb_train.npz","svdb_validation.npz",
    "selection.json","selected_model.pt","cascade_records.json","cascade_summary.json","review_digest.json","task_progress.json")


def validate(c):
    if (c["purpose"]!="svdb_development_qrs_classifier_alignment" or c["variants"]!=list(VARIANTS)
        or c["selection_scope"]!="same_svdb_development_validation_only" or c["seed"]!=20261224
        or not 1<=c["qrs_epochs"]<=30 or not 1<=c["beat_epochs"]<=30 or not 16<=c["qrs_draws"]<=4096
        or not 2<=c["qrs_batch"]<=32 or not 2<=c["batch_size"]<=256 or not 8<=c["draws_per_epoch"]<=65536
        or not 0<c["qrs_learning_rate"]<=.001 or not 0<c["learning_rate"]<=.001
        or not 0<=c["weight_decay"]<=.1 or not 1<=c["cpu_threads"]<=16 or not 1<=c["max_class_weight"]<=16
        or c["qrs_thresholds"]!=[.3,.5,.7] or not c["gate_grid"] or not all(0<=x<=1 for x in c["gate_grid"])
        or not 0<c["gate_min_precision"]<=1 or not 0<c["gate_min_recall"]<=1):
        raise ValueError("Unexpected alignment protocol")


def work_target(a):
    """Native source annotation mask is a supervision mask, not model input."""
    raw=np.asarray(a["raw"],np.float32);valid=np.asarray(a["valid"],bool)
    if raw.ndim!=1 or valid.shape!=raw.shape or not np.isfinite(raw).all():
        raise ValueError("Bad waveform")
    p=native_points(a["ref"],len(raw));w=resample_poly(raw,125,64).astype(np.float32)
    # Half-up coordinate mapping equivalent to SampleMap.
    native=np.minimum((2*np.arange(len(w),dtype=np.int64)*FS+250)//500,len(raw)-1)
    mask=valid[native];target=np.zeros(len(w),np.uint8);mapper=SampleMap(FS,250)
    for v in p[valid[p]]:
        j=mapper.source_to_target(int(v));target[max(0,j-5):min(len(w),j+6)]=1
    target[~mask]=0
    return dict(work=w,target=target,valid=mask)


def ref_map(a):
    return {int(v):int(c) for v,c in zip(a["ref"],a["y"],strict=True) if a["valid"][v]}


def localization(a,centers):
    p=native_points(centers,len(a["raw"]));ref=ref_map(a);scoped=p[a["valid"][p]]
    metrics={}
    for tol in (50,150):
        match=match_beats(ref,scoped,FS,tol)
        support=np.bincount(list(ref.values()),minlength=K) if ref else np.zeros(K,int)
        found=np.bincount([ref[r] for r,_ in match.pairs],minlength=K) if match.pairs else np.zeros(K,int)
        abs_error=[[] for _ in range(K)]
        for r,q in match.pairs:abs_error[ref[r]].append(abs(q-r)*1000/FS)
        metrics[str(tol)]=dict(qrs=summarize(match,FS),support=support.tolist(),matched=found.tolist(),
            by_class_abs_error_sum_ms=[float(sum(e)) for e in abs_error])
    return dict(tolerances=metrics,unknown_centers=int(len(p)-len(scoped)))


def pool_location(rows):
    out={}
    for t in ("50","150"):
        rr=[r["tolerances"][t] for r in rows];support=np.sum([r["support"] for r in rr],axis=0)
        found=np.sum([r["matched"] for r in rr],axis=0);error=np.sum([r["by_class_abs_error_sum_ms"] for r in rr],axis=0)
        out[t]=dict(qrs=pool_scores([r["qrs"] for r in rr]),by_class={c:dict(reference=int(support[i]),
            matched=int(found[i]),recall=float(found[i]/support[i]) if support[i] else None,
            timing_mae_ms=float(error[i]/found[i]) if found[i] else None) for i,c in enumerate(BEAT_CLASSES)})
    out["unknown_centers"]=sum(r["unknown_centers"] for r in rows)
    return out


def loc_objective(s):
    r=[s["50"]["by_class"][c]["recall"] for c in ("N","S","V")]
    if any(x is None for x in r):raise ValueError("Missing target-class reference")
    return .5*s["50"]["qrs"]["f1"]+.5*float(np.mean(r))


def score_map(a,centers,ids):
    """-2 unknown scope, -1 scored unmatched; neither is a beat class."""
    p=native_points(centers,len(a["raw"]));ref=ref_map(a)
    scoped=p[a["valid"][p]];m=match_beats(ref,scoped,FS,50);matched={q:ref[r] for r,q in m.pairs}
    target=np.array([matched.get(int(q),-1) if a["valid"][q] else -2 for q in p[ids]],np.int64)
    support=np.bincount(list(ref.values()),minlength=K) if ref else np.zeros(K,np.int64)
    return target,support


def cascade_counts(p,target,support,active,rejected=None):
    if p.shape!=(len(target),K) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError("Invalid cascade probabilities")
    pred=p.argmax(1);keep=(target!=-2)
    if rejected is not None:keep &= ~rejected
    if not np.asarray(active,bool)[pred].all():raise ValueError("Inactive prediction")
    tp=np.bincount(pred[keep&(target==pred)],minlength=K)
    predcount=np.bincount(pred[keep],minlength=K)
    if np.any(tp>support):raise ValueError("Reference accounting error")
    return summarize_counts(tp,predcount-tp,support-tp,active)


def full_gate(p,target,support,active,cfg):
    pred=p.argmax(1);scoped=target!=-2;gates={};trials={}
    for i,c in ((1,"S"),(2,"V")):
        rows=[]
        for t in cfg["gate_grid"]:
            keep=(pred==i)&scoped&(p[:,i]>=t);tp=int(np.sum(keep&(target==i)));fp=int(keep.sum())-tp
            rows.append(dict(threshold=t,tp=tp,fp=fp,fn=int(support[i])-tp,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(support[i]) if support[i] else None))
        good=[r for r in rows if r["precision"] is not None and r["recall"] is not None and
              r["precision"]>=cfg["gate_min_precision"] and r["recall"]>=cfg["gate_min_recall"]]
        best=max(good,key=lambda r:(r["recall"],r["precision"],r["threshold"])) if good else None
        gates[c]=best["threshold"] if best else None;trials[c]=rows
    return dict(temperature=1.0,gates=gates,trials=trials,selection_scope="full_detected_development_cascade",
                auto_confirm_allowed=False,calibration_claim=False)


def qrs_fit(torch,base,records,work,split,h2cfg,cfg,device,out,ident):
    from ecg_core.models.qrs import H2QRSNet,masked_qrs_loss
    torch.manual_seed(cfg["seed"]);model=H2QRSNet(h2cfg["training"]["channels"]).to(device)
    model.load_state_dict(base);opt=torch.optim.AdamW(model.parameters(),lr=cfg["qrs_learning_rate"],weight_decay=cfg["weight_decay"])
    width=4000;index=[];rare=[]
    for rid in split["train"]:
        for start in window_starts(len(work[rid]["work"]),width,2000):
            if work[rid]["valid"][start:start+width].mean()<.5:continue
            index.append((rid,start))
            a=records[rid];r=a["ref"];lo=start*FS/250;hi=(start+width)*FS/250
            rare.append(1.+min(8,int(np.sum((r>=lo)&(r<hi)&a["valid"][r]&(a["y"]==2)))))
    if not index:raise ValueError("No supervised QRS windows")
    w=np.asarray(rare,float);w=.5/len(w)+.5*w/w.sum();history=[];best=-1.;best_epoch=0;best_threshold=None
    for ep in range(1,cfg["qrs_epochs"]+1):
        rng=np.random.default_rng(cfg["seed"]+ep);ids=rng.choice(len(index),size=cfg["qrs_draws"],replace=True,p=w)
        model.train();loss_sum=0.
        for j in range(0,len(ids),cfg["qrs_batch"]):
            sel=[index[i] for i in ids[j:j+cfg["qrs_batch"]]]
            batch=lambda k:np.stack([work[r][k][s:s+width] for r,s in sel])
            x=torch.from_numpy(batch("work")[:,None,:]).to(device);y=torch.from_numpy(batch("target")).to(device)
            mask=torch.from_numpy(batch("valid")).to(device)
            opt.zero_grad(set_to_none=True)
            loss=masked_qrs_loss(model(x),y,mask,torch.tensor(12.,device=device))
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite QRS training")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            loss_sum+=float(loss.detach().cpu())*len(sel)
        prob={rid:infer_record(torch,model,work[rid],h2cfg,device) for rid in split["validation"]}
        trials=[]
        for t in cfg["qrs_thresholds"]:
            rr=[localization(records[r],decode_h2_native(prob[r],t,h2cfg["refractory_ms"],LENGTH,fs=FS)) for r in split["validation"]]
            score=pool_location(rr);trials.append(dict(threshold=t,score=score,objective=loc_objective(score)))
        winner=max(trials,key=lambda r:r["objective"]);history.append(dict(epoch=ep,loss=loss_sum/len(ids),trials=trials))
        ck=dict(state_dict=ckpt_model(model),epoch=ep,threshold=winner["threshold"],identity=ident)
        if winner["objective"]>best:
            best=winner["objective"];best_epoch=ep;best_threshold=winner["threshold"]
            atomic_torch_save(torch,ck,out/"qrs_best.pt")
        atomic_torch_save(torch,dict(**ck,optimizer=opt.state_dict(),history=history,best_epoch=best_epoch,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else []),out/"qrs_last.pt")
        write_json(out/"qrs_history.json",dict(epochs=history,best_epoch=best_epoch,best_threshold=best_threshold,best_objective=best))
        print("M8A QRS",ep,"/",cfg["qrs_epochs"],"objective",round(winner["objective"],4),flush=True)
    return best_epoch,best_threshold


def beat_fit(torch,base,arch,active,channels,domains,val,target,support,variant,cfg,device,out,ident):
    from ecg_core.models.beat_context import ContextBeatNet
    from ecg_core.models.beat import active_logits
    torch.manual_seed(cfg["seed"])
    model=ContextBeatNet(channels,arch!="local").to(device);model.load_state_dict(base)
    mask=torch.as_tensor(active,dtype=torch.bool,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    fractions={"detected_only":(1.,0.,0.),"detected_replay":(.5,0.,.5),"hybrid_replay":(.25,.25,.5)}[variant]
    weights=[weights_for(d["y"],cfg["max_class_weight"])[2] for d in domains]
    history=[];best=-1.;best_epoch=0
    for ep in range(1,cfg["beat_epochs"]+1):
        rng=np.random.default_rng(cfg["seed"]+ep);sampled=[]
        for d,w,f in zip(domains,weights,fractions,strict=True):
            n=int(cfg["draws_per_epoch"]*f)
            if n:
                ids,_=train_indices(d["y"],w,rng,n)
                sampled.append({k:d[k][ids] for k in ("x","rr","context","y")})
        train=concat(sampled,("x","rr","context","y"));order=rng.permutation(len(train["y"]))
        model.train();loss_sum=0.
        for j in range(0,len(order),cfg["batch_size"]):
            ix=order[j:j+cfg["batch_size"]]
            x=torch.from_numpy(train["x"][ix,None,:]).to(device);rr=torch.from_numpy(train["rr"][ix]).to(device)
            context=torch.from_numpy(variant_context(train["context"][ix],arch)).to(device);y=torch.from_numpy(train["y"][ix]).to(device)
            opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(active_logits(model(x,rr,context),mask),y)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite beat loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            loss_sum+=float(loss.detach().cpu())*len(ix)
        p=infer(torch,model,val,active,cfg,device,arch);metrics=cascade_counts(p,target,support,active);obj=selection_score(metrics)
        history.append(dict(epoch=ep,loss=loss_sum/len(order),draws=len(order),objective=obj,cascade=metrics))
        ck=dict(state_dict=ckpt_model(model),epoch=ep,variant=variant,architecture=arch,active=active.tolist(),identity=ident)
        if obj>best:
            best=obj;best_epoch=ep;atomic_torch_save(torch,ck,out/f"{variant}_best.pt")
            save_npz(out/f"{variant}_validation.npz",probabilities=p,target=target,source_sample=val["source_sample"],record_id=val["record_id"])
        atomic_torch_save(torch,dict(**ck,optimizer=opt.state_dict(),history=history,best_epoch=best_epoch,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else []),out/f"{variant}_last.pt")
        write_json(out/f"{variant}_history.json",dict(epochs=history,best_epoch=best_epoch,best_objective=best))
        print("M8A",variant,ep,"/",cfg["beat_epochs"],"cascade macro",round(obj,4),flush=True)
    return dict(variant=variant,best_epoch=best_epoch,objective=best)


def run(cfg,m7cfg,h2cfg,h4cfg,m5cfg,cascadecfg,project,out,commit):
    import torch
    from wfdb.processing import xqrs_detect
    from ecg_core.models.qrs import H2QRSNet
    from ecg_core.models.beat_context import ContextBeatNet
    validate(cfg);out=Path(out);out.mkdir(parents=True,exist_ok=False);exp=Path(project)/"experiments"
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(cfg["cpu_threads"],os.cpu_count() or 1));torch.use_deterministic_algorithms(True,warn_only=True)
    if device.type=="cuda":torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    ident=dict(config=cfg,git_commit=commit,packages=runtime_versions(),device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,record_proxy_only=True,auto_confirm_allowed=False)
    state=dict(status="running",identity=ident,started_utc=utc());progress={t:dict(status="pending") for t in TASKS};files=set();task=None
    write_json(out/"run_manifest.json",state)
    def start(t):
        nonlocal task
        task=t;progress[t]=dict(status="running",started_utc=utc());write_json(out/"task_progress.json",progress);print("M8A START",t,flush=True)
    def done(t,names):
        files.update(names);progress[t].update(status="complete",completed_utc=utc(),artifact_sha256={f:hash_file(out/f) for f in names})
        write_json(out/"task_progress.json",progress);print("M8A DONE",t,flush=True)
    try:
        start(TASKS[0])
        paths=list(exp.glob("m7_svdb_transfer_*"))
        if len(paths)!=1:raise ValueError("Exactly one M7 archive required")
        m7p=paths[0];s,why=verify_run(m7p,M7_REQUIRED)
        if s!="verified":raise ValueError("M7 archive: "+why)
        m7=read(m7p/"metrics.json");audit=read(m7p/"source_audit.json");split=split_inventory(m7cfg)
        if (m7["identity"]["config"]!=m7cfg or read(m7p/"split_manifest.json")["splits"]!=split or audit["reserved_accessed"]!=0
            or audit["overlap"]["matches"] or set(x["record_id"] for x in audit["records"])!=set(split["train"]+split["validation"])):
            raise ValueError("Frozen SVDB scope mismatch")
        prior,m5,manifest=prior_archive(exp,m5cfg,h4cfg)
        if m7["identity"]["m5"]["run"]!=prior.name or m7["identity"]["m5"]["metrics_sha256"]!=hash_file(prior/"metrics.json"):
            raise ValueError("M7 MITDB provenance mismatch")
        old=verify_cached_data(prior,manifest,h2cfg)
        p,mc,_=frozen_m5(exp,cascadecfg);h2pin=mc["identity"]["h2"]
        h2,hm,h2id=load_pinned_model(torch,exp,dict(run_id=h2pin["source_run"],metrics_sha256=h2pin["metrics_sha256"]),h2cfg,"h2")
        if h2id!=h2pin:raise ValueError("Frozen H2 checkpoint provenance mismatch")
        h2=h2.to(device);h2base=ckpt_model(h2)
        ck=torch.load(m7p/"selected_model.pt",map_location="cpu",weights_only=True)
        if ck["identity"]!=m7["identity"] or ck["selection_sha256"]!=hash_file(m7p/"selection.json"):
            raise ValueError("Selected M7 checkpoint identity mismatch")
        arch=ck["architecture"];active=np.asarray(ck["active"],bool);channels=m7["identity"]["channels"];base=ck["state_dict"]
        model=ContextBeatNet(channels,arch!="local").to(device);model.load_state_dict(base)
        records={};work={};oracle={}
        for row in audit["records"]:
            rid=row["record_id"];name="svdb_record_"+rid+".npz"
            if row["cache"]!=name or hash_file(m7p/name)!=row["cache_sha256"] or rid in split["reserved"]:raise ValueError("Source cache mismatch")
            with np.load(m7p/name,allow_pickle=False) as z:a={k:z[k] for k in z.files}
            if len(a["raw"])!=LENGTH or hashlib.sha256(a["raw"].astype("<f4").tobytes()).hexdigest()!=row["signal_sha256"]:
                raise ValueError("Native waveform mismatch")
            records[rid]=a;work[rid]=work_target(a)
        for v in ("train","validation"):
            with np.load(m7p/f"svdb_{v}.npz",allow_pickle=False) as z:oracle[v]={k:z[k] for k in FIELDS}
            if set(oracle[v]["record_id"])!=set(split[v]):raise ValueError("Oracle split mismatch")
        ident.update(m7=dict(run=m7p.name,metrics_sha256=hash_file(m7p/"metrics.json")),h2=h2id,
                     m5=dict(run=prior.name,metrics_sha256=hash_file(prior/"metrics.json")),architecture=arch,channels=channels,
                     reserved_accessed=0,split_manifest_sha256=hash_file(m7p/"split_manifest.json"))
        write_json(out/"run_manifest.json",state);write_json(out/"source_verification.json",ident);done(TASKS[0],["source_verification.json"])
        start(TASKS[1]);centers={tag:{} for tag in DETECTORS};mapper=SampleMap(FS,250)
        for rid in split["validation"]:
            a=records[rid]
            with np.load(m7p/f"cascade_{rid}.npz",allow_pickle=False) as z:centers["native_xqrs"][rid]=z["centers"].copy()
            pos=xqrs_detect(sig=work[rid]["work"],fs=250,verbose=False)
            centers["work_xqrs"][rid]=np.array(sorted({mapper.target_to_source(int(v)) for v in pos if 0<=mapper.target_to_source(int(v))<LENGTH}),np.int64)
            prob=infer_record(torch,h2,work[rid],h2cfg,device)
            centers["frozen_h2"][rid]=np.array(decode_h2_native(prob,hm["best_threshold"],h2cfg["refractory_ms"],LENGTH,fs=FS),np.int64)
        scores=lambda tag:pool_location([localization(records[r],centers[tag][r]) for r in split["validation"]])
        loc={tag:scores(tag) for tag in DETECTORS[:3]}
        write_json(out/"localization_baselines.json",loc);done(TASKS[1],["localization_baselines.json"])
        start(TASKS[2])
        ep,thr=qrs_fit(torch,h2base,records,work,split,h2cfg,cfg,device,out,ident)
        qck=torch.load(out/"qrs_best.pt",map_location="cpu",weights_only=True)
        if qck["identity"]!=ident or qck["epoch"]!=ep or qck["threshold"]!=thr:raise ValueError("QRS selection provenance mismatch")
        adapted=H2QRSNet(h2cfg["training"]["channels"]).to(device);adapted.load_state_dict(qck["state_dict"])
        done(TASKS[2],["qrs_best.pt","qrs_last.pt","qrs_history.json"])
        start(TASKS[3])
        def detect(rid,tag):
            if tag=="native_xqrs":return native_points(xqrs_detect(sig=records[rid]["raw"],fs=FS,verbose=False),LENGTH)
            if tag=="work_xqrs":
                pos=xqrs_detect(sig=work[rid]["work"],fs=250,verbose=False)
                return np.array(sorted({mapper.target_to_source(int(v)) for v in pos if 0<=mapper.target_to_source(int(v))<LENGTH}),np.int64)
            net,threshold=(h2,hm["best_threshold"]) if tag=="frozen_h2" else (adapted,thr)
            return np.array(decode_h2_native(infer_record(torch,net,work[rid],h2cfg,device),threshold,h2cfg["refractory_ms"],LENGTH,fs=FS),np.int64)
        for rid in split["validation"]:centers["adapted_h2"][rid]=detect(rid,"adapted_h2")
        loc["adapted_h2"]=scores("adapted_h2")
        detector=max(DETECTORS,key=lambda t:loc_objective(loc[t]))
        compare={};names=[]
        for tag in DETECTORS:
            rows=[];payload={}
            for rid in split["validation"]:
                a=records[rid];p=centers[tag][rid];d,ix=features(a,p,rid,h4cfg,False);q=infer(torch,model,d,active,cfg,device,arch)
                rows.append(score_detected(a,detected_rows(p,ix,q),active));payload[rid+"_centers"]=p;payload[rid+"_indices"]=ix;payload[rid+"_p"]=q
            compare[tag]=pool_detected(rows,active);f=f"detector_{tag}.npz";save_npz(out/f,**payload);names.append(f)
        ds=dict(detector=detector,objective="half 50ms QRS F1 + half N/S/V mean localization recall",scores={k:loc_objective(v) for k,v in loc.items()},
                adapted_best_epoch=ep,adapted_threshold=thr,automatic_promotion=False)
        write_json(out/"detector_selection.json",ds);write_json(out/"localization_comparison.json",loc);write_json(out/"frozen_m7_detector_comparison.json",compare)
        done(TASKS[3],names+["detector_selection.json","localization_comparison.json","frozen_m7_detector_comparison.json"])
        start(TASKS[4]);train_parts=[];train_audit={};val_parts=[];targets=[];support=np.zeros(K,np.int64);val_cache={}
        for rid in split["train"]+split["validation"]:
            a=records[rid];p=centers[detector].get(rid)
            if p is None:p=detect(rid,detector)
            d,ix=features(a,p,rid,h4cfg,False);target,s=score_map(a,p,ix)
            if rid in split["train"]:
                good=target>=0;train_parts.append({**{k:d[k][good] for k in FIELDS if k!="y"},"y":target[good]})
                train_audit[rid]=dict(matched=int(good.sum()),unmatched=int((target==-1).sum()),unknown=int((target==-2).sum()),support=s.tolist())
            else:
                val_parts.append(d);targets.append(target);support+=s;val_cache[rid]=(p,ix,d)
        train=concat(train_parts);val=concat(val_parts,tuple(k for k in FIELDS if k!="y"));target=np.concatenate(targets)
        sufficient=audit_support(train,m7cfg)
        if not sufficient["adequate"]:raise ValueError("Insufficient matched train support")
        save_npz(out/"matched_train.npz",**train)
        save_npz(out/"detected_validation.npz",**val,target=target,support=support)
        write_json(out/"training_alignment_audit.json",dict(train_records=train_audit,support=sufficient,
            unmatched_not_training_labels=True,detector_fitted_on_same_train=detector=="adapted_h2"))
        done(TASKS[4],["matched_train.npz","detected_validation.npz","training_alignment_audit.json"])
        p0=infer(torch,model,val,active,cfg,device,arch)
        candidates=[dict(variant="frozen_m7",best_epoch=0,objective=selection_score(cascade_counts(p0,target,support,active)))]
        for t,v in zip(TASKS[5:8],VARIANTS,strict=True):
            start(t);candidates.append(beat_fit(torch,base,arch,active,channels,(train,oracle["train"],old["train"]),val,target,support,v,cfg,device,out,ident))
            done(t,[f"{v}_{x}" for x in ("best.pt","last.pt","history.json","validation.npz")])
        start(TASKS[8]);best=max(candidates,key=lambda x:x["objective"]);v=best["variant"]
        if v!="frozen_m7":
            b=torch.load(out/f"{v}_best.pt",map_location="cpu",weights_only=True)
            if b["identity"]!=ident or b["epoch"]!=best["best_epoch"] or b["variant"]!=v or b["active"]!=active.tolist():
                raise ValueError("H4 selection mismatch")
            model.load_state_dict(b["state_dict"])
        prob=infer(torch,model,val,active,cfg,device,arch)
        if abs(selection_score(cascade_counts(prob,target,support,active))-best["objective"])>1e-10:
            raise ValueError("Selected cascade score differs from archive")
        gate=full_gate(prob,target,support,active,cfg)
        selection=dict(detector=ds,selected=best,candidates=candidates,policy=gate,automatic_promotion=False,
                       selection_scope=cfg["selection_scope"],reserved_accessed=0)
        write_json(out/"selection.json",selection)
        atomic_torch_save(torch,dict(state_dict=ckpt_model(model),architecture=arch,active=active.tolist(),identity=ident,
            selection_sha256=hash_file(out/"selection.json")),out/"selected_beat_model.pt")
        # Store detector weights only when neural; frozen comparator remains source-pinned.
        if detector=="adapted_h2":atomic_torch_save(torch,qck,out/"selected_qrs_model.pt")
        elif detector=="frozen_h2":atomic_torch_save(torch,dict(state_dict=h2base,threshold=hm["best_threshold"],identity=ident),out/"selected_qrs_model.pt")
        summary={};details={};names=[];offset=0
        for rid in split["validation"]:
            a=records[rid];p,ix,d=val_cache[rid];n=len(ix);q=prob[offset:offset+n];offset+=n
            details[rid]={k:score_detected(a,detected_rows(p,ix,q,gate if k=="review" else None),active) for k in ("raw","review")}
            f=f"selected_{rid}.npz";save_npz(out/f,centers=p,crop_indices=ix,probabilities=q);names.append(f)
        if offset!=len(prob):raise ValueError("Prediction row mismatch")
        for k in ("raw","review"):summary[k]=pool_detected([r[k] for r in details.values()],active)
        if summary["raw"]["classes"]!=cascade_counts(prob,target,support,active):raise ValueError("Fast and full cascade accounting differs")
        write_json(out/"selected_cascade.json",dict(aggregate=summary,records=details))
        names += ["selection.json","selected_beat_model.pt","selected_cascade.json"]
        if (out/"selected_qrs_model.pt").is_file():names.append("selected_qrs_model.pt")
        done(TASKS[8],names)
        start(TASKS[9]);reg={}
        for s in ("validation","test"):
            d=old[s];q=infer(torch,model,d,active,cfg,device,arch);reg[s]=report(d["y"],q,active,d["patient_group"])
            save_npz(out/f"mitdb_{s}.npz",probabilities=q,reference_class=d["y"],record_id=d["record_id"],source_sample=d["source_sample"])
        write_json(out/"mitdb_regression.json",reg);done(TASKS[9],["mitdb_regression.json","mitdb_validation.npz","mitdb_test.npz"])
        start(TASKS[10]);digest=dict(research_only=True,reserved_accessed=0,localization=loc,detector_selection=ds,
            m7_frozen_detector_comparison=compare,selection=selection,selected_cascade=summary,
            exposed_mitdb={s:dict(m7=m7["digest"]["exposed_mitdb_regression"][s]["m7"],m8a=reg[s]["overall"]) for s in reg},
            matched_training_support=sufficient,limitations=["Same exposed SVDB development validation; no independent patient claim",
                "Reference tolerance compares fiducial alignment, not clinical correctness","Detector may fit the training records used to match H4 crops",
                "H8 pattern proxy only; no clinical event validation","No automatic promotion; reserved 30 not accessed"])
        write_json(out/"review_digest.json",digest);done(TASKS[10],["review_digest.json"])
        files.add("task_progress.json");metrics=dict(status="complete",identity=ident,selection=selection,digest=digest,task_status=progress,
            artifact_sha256={f:hash_file(out/f) for f in sorted(files)})
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),metrics_sha256=hash_file(out/"metrics.json"));write_json(out/"run_manifest.json",state)
        print("M8A_ALIGNMENT_READY_FOR_REVIEW",out,flush=True);return metrics
    except Exception as e:
        if task:progress[task].update(status="failed",error=f"{type(e).__name__}: {e}")
        write_json(out/"task_progress.json",progress);state.update(status="failed",failed_task=task,error=str(e));write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","m7-config","h2-config","h4-config","m5-config","cascade-config","project","run-dir"):p.add_argument("--"+k,required=True)
    a=p.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.m7_config),read(a.h2_config),read(a.h4_config),read(a.m5_config),read(a.cascade_config),a.project,a.run_dir,commit)


if __name__=="__main__":main()
