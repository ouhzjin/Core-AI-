"""Bounded new-source H4 transfer study; record proxies, not patient-independent validation.

SVDB held reservation is never passed to the reader. No inference or training on
reserved records. Existing MITDB train-only replay; old validation/test only
evaluated AFTER fixation. All outputs are private research artifacts.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import resample_poly

from ecg_core.data.beat import rr_features, validate_config as validate_h4
from ecg_core.data.beat_context import context_features
from ecg_core.data.butqdb import hash_file, retry, write_json
from ecg_core.data.contracts import SampleMap, to_mv
from ecg_core.data.labels import BEAT_CLASSES, MITDB_MAP
from ecg_core.evaluation.beat import classification_metrics, summarize_counts
from ecg_core.evaluation.patterns import make_stream, detect_patterns, match_pattern_events, score_events, summarize as summarize_patterns
from ecg_core.evaluation.qrs import match_beats, summarize
from ecg_core.evaluation.qrs_guard import pool_scores
from ecg_core.training.beat import infer as infer_legacy
from ecg_core.training.h3_batch import read, utc
from ecg_core.training.h4_context_batch import (prior_archive, verify_cached_data, infer, variant_context,
    report, select_gate, reject_mask, train_indices, aligned_previous)
from ecg_core.training.h4_long_upgrade import weights_for, save_npz, selection_score
from ecg_core.training.long_cascade import native_points, score_cascade
from ecg_core.training.quality import atomic_torch_save, ckpt_model, runtime_versions
from scripts.workbench import verify_run

RECORDS=tuple(str(i) for i in (*range(800,813),*range(820,830),*range(840,895)))
FS=128
LENGTH=1800*FS
K=len(BEAT_CLASSES)
VARIANTS=("svdb_only","mixed_replay","mixed_hard")
TASKS=("01_frozen_chain_and_split","02_development_source_audit","03_frozen_baselines",
       "04_svdb_only","05_mixed_replay","06_mixed_hard","07_freeze_validation_selection",
       "08_detected_validation_cascade","09_exposed_mitdb_regression","10_review_digest")
URL="https://physionet.org/content/svdb/1.0.0/"
FIELDS=("x","rr","context","y","source_sample","record_id","patient_group")
M6_REQUIRED=("task_progress.json","source_verification.json","fold_manifest.json","selection.json",
             "selected_model.pt","review_digest.json","internal_comparison.json","external_comparison.json")


def validate(cfg):
    if (cfg["purpose"],cfg["dataset"],cfg["version"],cfg["source_fs_hz"],cfg["work_fs_hz"],
        cfg["lead_index"],cfg["record_seconds"],cfg["split_counts"],cfg["variants"],
        cfg["location_tolerances_ms"],cfg["selection_scope"],cfg["reserved_scope"]) != (
        "svdb_record_proxy_development_transfer_research","svdb","1.0.0",128,250,0,1800,[36,12,30],
        list(VARIANTS),[50,150],"svdb_development_validation_record_proxy_only","do_not_retrieve_reserved_30_records"):
        raise ValueError("Unexpected fixed SVDB protocol")
    if not (cfg["seed"]==20261223 and 1<=cfg["epochs"]<=50 and 2<=cfg["batch_size"]<=256 and 1<=cfg["draws_per_epoch"]<=100000
            and 0<cfg["learning_rate"]<=.01 and 0<=cfg["weight_decay"]<=.1 and 1<=cfg["cpu_threads"]<=16
            and 1<=cfg["max_class_weight"]<=16 and 0<=cfg["hard_fraction"]<=.5
            and 1<=cfg["hard_top"]<=10000 and 1<=cfg["hard_mining_every"]<=10
            and cfg["minimum_target_support"]>=1 and cfg["minimum_target_records"]>=2
            and 0<cfg["gate_min_precision"]<=1 and 0<cfg["gate_min_recall"]<=1
            and cfg["temperature_grid"] and all(.1<=t<=5 for t in cfg["temperature_grid"])
            and cfg["gate_grid"] and all(0<=t<=1 for t in cfg["gate_grid"])):
        raise ValueError("Invalid SVDB training config")


def split_inventory(cfg):
    # Stable predeclared hash ordering from public RECORDS inventory, no labels.
    ranked=sorted(RECORDS,key=lambda r:hashlib.sha256(f"svdb-v1:{cfg['seed']}:{r}".encode()).hexdigest())
    return {s:sorted(ids) for s,ids in zip(("train","validation","reserved"),
                (ranked[:36],ranked[36:48],ranked[48:]),strict=True)}


def reference(samples,symbols,notes,length):
    p=np.asarray(samples,dtype=np.int64)
    if p.ndim!=1 or len(p)!=len(symbols) or len(p)!=len(notes) or np.any(np.diff(p)<0):
        raise ValueError("Malformed native annotation stream")
    valid=np.ones(length,bool);edge=round(.5*FS);margin=round(.3*FS)
    valid[:edge]=False;valid[-edge:]=False
    refs=[];labels=[];uncertain=Counter();start=None
    for a,s,n in zip(p,symbols,notes,strict=True):
        a=int(a)
        if not 0<=a<length:uncertain["out_of_range"]+=1;continue
        lo=max(0,a-margin);hi=min(length,a+margin+1)
        if s in MITDB_MAP:
            refs.append(a);labels.append(BEAT_CLASSES.index(MITDB_MAP[s]))
        elif s=="[":
            if start is None:start=lo
            uncertain["flutter_start"]+=1
        elif s=="]":
            valid[0 if start is None else start:hi]=False;start=None;uncertain["flutter_end"]+=1
        # A rhythm or comment marker is not a beat. Uncertain or artifact-like
        # markers including explicit signal-quality change only receive local mask.
        elif s not in {"+",'"'} or any(t in (n or "").upper() for t in ("MISSB","TAPE SLIP")):
            valid[lo:hi]=False;uncertain[s]+=1
    if start is not None:valid[start:]=False
    refs=np.asarray(refs,np.int64);y=np.asarray(labels,np.int64)
    if np.any(np.diff(refs)<=0):raise ValueError("Duplicate mapped beats")
    return refs,y,valid,dict(uncertain)


def read_source(rid):
    import wfdb
    if rid not in RECORDS:raise ValueError("Unknown SVDB record")
    rec=retry(lambda:wfdb.rdrecord(rid,pn_dir="svdb/1.0.0",channels=[0],physical=True))
    ann=retry(lambda:wfdb.rdann(rid,"atr",pn_dir="svdb/1.0.0"))
    if rec.fs!=FS or rec.p_signal.shape!=(LENGTH,1):raise ValueError("SVDB sample extent/rate mismatch")
    x=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
    if not np.isfinite(x).all():raise ValueError("Nonfinite source; do not impute silently")
    notes=list(ann.aux_note) if ann.aux_note is not None else [""]*len(ann.sample)
    refs,y,valid,uncertain=reference(ann.sample,ann.symbol,notes,len(x))
    if not valid[refs].any():raise ValueError("No scored reference beats")
    arrays=dict(raw=x,ref=refs,y=y,valid=valid,annotation_sample=np.asarray(ann.sample,np.int64),
                annotation_symbol=np.asarray(ann.symbol,dtype=str),annotation_note=np.asarray(notes,dtype=str))
    # Keep annotation notes only in private native cache; no demographic header text.
    meta=dict(record_id=rid,record_proxy="svdb:"+rid,source_fs_hz=FS,source_lead=rec.sig_name[0],
        source_unit=rec.units[0],work_unit="mV",source_start=0,source_end_exclusive=len(x),
        signal_sha256=hashlib.sha256(x.tobytes()).hexdigest(),raw_symbol_counts=dict(Counter(ann.symbol)),
        mapped_counts=np.bincount(y,minlength=K).tolist(),scored_counts=np.bincount(y[valid[refs]],minlength=K).tolist(),
        unassessed_seconds=float((~valid).sum()/FS),ambiguous_annotations=uncertain)
    return arrays,meta


def features(a,positions,record_id,h4_cfg,oracle):
    """Native mask ONLY for reference-based fitting/evaluation, never detected input."""
    x=a["raw"];p=native_points(positions,len(x));valid=a["valid"] if oracle else np.ones(len(x),bool)
    work=resample_poly(x,125,64).astype(np.float32)
    m=SampleMap(FS,250);pre=h4_cfg["pre_samples"];post=h4_cfg["post_samples"]
    rr=rr_features(p,valid,h4_cfg["rr_context_intervals"],source_fs=FS)
    crops=[];indices=[];crop_ok=[]
    for i,v in enumerate(p):
        j=m.source_to_target(int(v))
        if j-pre<0 or j+post>len(work) or not valid[v]:continue
        crops.append(work[j-pre:j+post]);indices.append(i)
        lo=max(0,m.target_to_source(j-pre));hi=min(len(x),m.target_to_source(j+post-1)+1)
        crop_ok.append(bool(valid[lo:hi].all()))
    ids=np.asarray(indices,np.int64);z=np.asarray(crops,np.float32).reshape(-1,200);rr=rr[ids]
    rid=np.full(len(ids),record_id);pos=p[ids]
    d=dict(x=z,rr=rr,context=context_features(z,rr,pos,rid,FS,np.asarray(crop_ok,bool)),
           source_sample=pos,record_id=rid,patient_group=np.full(len(ids),"svdb:"+record_id))
    if oracle:d["y"]=a["y"][ids]
    return d,ids


def concat(parts,keys=FIELDS):
    return {k:np.concatenate([d[k] for d in parts]) for k in keys}


def rr_signatures(positions,fs):
    """Conservative duplicate-screening proxy: distinctive 32-interval sequences.
    A negative result cannot establish independence (rate jitter and edits may evade it).
    """
    rr=np.diff(np.asarray(positions))/fs
    if len(rr)<32:return set()
    q=np.round(rr*50).astype(np.int32) # 20ms bins
    wins=np.lib.stride_tricks.sliding_window_view(q,32)
    return {w.tobytes() for w in wins if np.ptp(w)>=12 and len(np.unique(w))>=12}


def audit_overlap(records,old_data):
    native={};signatures={};matches=[]
    for s,d in old_data.items():
        for rid in np.unique(d["record_id"]):
            for sig in rr_signatures(d["source_sample"][d["record_id"]==rid],360):
                signatures.setdefault(sig,("mitdb",s,str(rid)))
    for rid,(a,meta) in records.items():
        digest=meta["signal_sha256"]
        if digest in native:matches.append(dict(kind="exact_native_signal",left=native[digest],right=rid))
        native[digest]=rid
        current=("svdb",meta["split"],rid)
        for sig in rr_signatures(a["ref"],FS):
            first=signatures.setdefault(sig,current)
            if first!=current:
                flag=dict(kind="distinctive_32_rr_signature_match",left=list(first),right=list(current))
                if flag not in matches:matches.append(flag)
    return dict(matches=matches,patient_identity_verified=False,cross_dataset_independence_verified=False,
                method="native waveform SHA256 plus distinctive 32 RR intervals rounded to 20ms; not exhaustive")


def audit_support(d,cfg):
    by_class={}
    for i,c in enumerate(BEAT_CLASSES):
        ix=d["y"]==i;by_class[c]=dict(beats=int(ix.sum()),record_proxies=len(set(d["record_id"][ix])))
    adequate=all(by_class[c]["beats"]>=cfg["minimum_target_support"] and
                 by_class[c]["record_proxies"]>=cfg["minimum_target_records"] for c in ("N","S","V"))
    return dict(beats=len(d["y"]),record_proxies=len(set(d["record_id"])),by_class=by_class,adequate=adequate)


def archive(exp,old,m6_cfg,h4_cfg):
    p=[x for x in exp.glob("m6_h4_context_*") if x.is_dir()]
    if len(p)!=1:raise ValueError("Exactly one M6 archive required")
    p=p[0];s,why=verify_run(p,M6_REQUIRED)
    if s!="verified":raise ValueError("M6 verification: "+why)
    m=read(p/"metrics.json");sel=read(p/"selection.json")
    if (m["identity"]["config"]!=m6_cfg or m["identity"]["h4_input"]!=h4_cfg
        or m["identity"]["prior"]["run"]!=old.name
        or m["identity"]["prior"]["metrics_sha256"]!=hash_file(old/"metrics.json")
        or m["identity"]["prior"]["dataset_manifest_sha256"]!=hash_file(old/"dataset_manifest.json")
        or sel!=m["selection"] or sel["automatic_promotion"] or not sel["no_test_selection"]):
        raise ValueError("M6 pinned source mismatch")
    return p,m,sel


def draw_epoch(new,old,new_w,old_w,variant,rng,cfg,hard):
    n=cfg["draws_per_epoch"]
    new_n=n if variant=="svdb_only" else n//2
    ni,nh=train_indices(new["y"],new_w,rng,new_n,hard if variant=="mixed_hard" else None,cfg["hard_fraction"])
    if variant=="svdb_only":return ni,nh,len(ni),0
    oi,_=train_indices(old["y"],old_w,rng,n-new_n)
    order=np.concatenate((ni,oi+len(new["y"])))
    rng.shuffle(order)
    return order,nh,len(ni),len(oi)


def fit(torch,base,base_active,architecture,new,old,val,variant,cfg,device,out,identity):
    from ecg_core.models.beat_context import ContextBeatNet
    from ecg_core.models.beat import active_logits
    torch.manual_seed(cfg["seed"])
    if device.type=="cuda":torch.cuda.manual_seed_all(cfg["seed"])
    model=ContextBeatNet(identity["channels"],architecture!="local").to(device)
    model.load_state_dict(base)
    ncounts,na,nw=weights_for(new["y"],cfg["max_class_weight"])
    ocounts,oa,ow=weights_for(old["y"],cfg["max_class_weight"])
    active=base_active|na|(oa if variant!="svdb_only" else False)
    d=new if variant=="svdb_only" else concat((new,old))
    mask=torch.as_tensor(active,dtype=torch.bool,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    history=[];hard=None;best=-1.;best_epoch=0
    for ep in range(1,cfg["epochs"]+1):
        if variant=="mixed_hard" and (ep-1)%cfg["hard_mining_every"]==0:
            p=infer(torch,model,new,active,cfg,device,architecture)
            ix=np.flatnonzero(new["y"]!=1)
            hard=ix[np.argsort(-p[ix,1],kind="stable")[:cfg["hard_top"]]]
        rng=np.random.default_rng(cfg["seed"]+ep)
        order,nh,nn,no=draw_epoch(new,old,nw,ow,variant,rng,cfg,hard)
        model.train();loss_sum=0.
        for j in range(0,len(order),cfg["batch_size"]):
            ix=order[j:j+cfg["batch_size"]]
            x=torch.from_numpy(d["x"][ix,None,:]).to(device)
            rr=torch.from_numpy(d["rr"][ix]).to(device)
            context=torch.from_numpy(variant_context(d["context"][ix],architecture)).to(device)
            y=torch.from_numpy(d["y"][ix]).to(device)
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(active_logits(model(x,rr,context),mask),y)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite transfer loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();loss_sum+=float(loss.detach().cpu())*len(ix)
        p=infer(torch,model,val,active,cfg,device,architecture)
        score=classification_metrics(val["y"],p.argmax(1),active);objective=selection_score(score)
        history.append(dict(epoch=ep,loss=loss_sum/len(order),new_draws=nn,replay_draws=no,
             hard_draws=nh,validation=score,objective=objective))
        ck=dict(state_dict=ckpt_model(model),active=active.tolist(),variant=variant,architecture=architecture,
                identity=identity,epoch=ep)
        if objective>best:
            best=objective;best_epoch=ep
            atomic_torch_save(torch,ck,out/f"{variant}_best.pt")
            save_npz(out/f"{variant}_validation.npz",probabilities=p,reference_class=val["y"],
                     record_id=val["record_id"],source_sample=val["source_sample"])
        atomic_torch_save(torch,dict(**ck,optimizer=opt.state_dict(),history=history,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
            hard_pool=hard.tolist() if hard is not None else [],best_epoch=best_epoch),out/f"{variant}_last.pt")
        write_json(out/f"{variant}_history.json",dict(variant=variant,epochs=history,best_epoch=best_epoch,
            best_objective=best,new_counts=ncounts.tolist(),old_counts=ocounts.tolist()))
        print("M7",variant,"epoch",ep,"/",cfg["epochs"],"loss",round(loss_sum/len(order),5),
              "validation N/S/V macro",round(objective,4),"replay",no,"hard",nh,flush=True)
    return dict(variant=variant,best_epoch=best_epoch,objective=best,active=active.tolist())


def probabilities_file(path,d,p):
    save_npz(path,probabilities=p,reference_class=d["y"],record_id=d["record_id"],source_sample=d["source_sample"])


def detected_rows(centers,ids,p,policy=None):
    q,rejected=reject_mask(p,policy) if policy is not None else (p,np.zeros(len(p),bool))
    rows=[dict(source_sample=int(v),class_label=None,class_probabilities=None,reason="incomplete_crop",
               requires_review=True,auto_confirm_allowed=False) for v in centers]
    for i,z,rej in zip(ids,q,rejected,strict=True):
        rows[i].update(class_label=None if rej else BEAT_CLASSES[int(z.argmax())],
                       class_probabilities=None if rej else z.tolist(),reason="review_referred" if rej else None)
    return rows


def score_detected(a,rows,active):
    valid=a["valid"];ref={int(i):BEAT_CLASSES[int(y)] for i,y in zip(a["ref"],a["y"],strict=True) if valid[i]}
    scoped=[r for r in rows if valid[r["source_sample"]]]
    score,mapping=score_cascade(ref,scoped,FS,50,active)
    loc150=summarize(match_beats(ref,[r["source_sample"] for r in scoped],FS,150),FS)
    rule=dict(source_fs_hz=FS,max_adjacent_rr_seconds=3.0,min_periodic_anchors=3)
    ref_stream=make_stream(np.asarray(sorted(ref),np.int64),valid,{i:(c,1.) for i,c in ref.items()})
    ref_events=detect_patterns(ref_stream,valid,rule)
    classes={r["source_sample"]:(r["class_label"],max(r["class_probabilities"]) if r["class_probabilities"] else None) for r in scoped}
    stream=make_stream(np.asarray(sorted(classes),np.int64),valid,classes)
    cand=detect_patterns(stream,valid,rule);matches=match_pattern_events(ref_events,cand,mapping,"exact_evidence")
    counts=Counter(r["class_label"] for r in scoped)
    return dict(score=score,location_150=loc150,unknown_scope_centers=len(rows)-len(scoped),
        scoped_centers=len(scoped),observed_centers=len(rows),
        class_count_error={c:counts[c]-sum(v==c for v in ref.values()) for c in BEAT_CLASSES},
        pattern_proxy=score_events(ref_events,cand,matches),clinical_pattern_reference=False)


def pool_detected(rows,active):
    scores=[r["score"] for r in rows]
    return dict(location_50=pool_scores([r["location"] for r in scores]),location_150=pool_scores([r["location_150"] for r in rows]),
        classes=summarize_counts(*(np.sum([r[k] for r in scores],axis=0) for k in ("tp","fp","fn")),active),
        matched_confusion=np.sum([r["matched_class_confusion"] for r in scores],axis=0).tolist(),
        unclassified=sum(r["unclassified"] for r in scores),unknown_scope_centers=sum(r["unknown_scope_centers"] for r in rows),
        scoped_centers=sum(r["scoped_centers"] for r in rows),
        mean_absolute_record_count_error={c:float(np.mean([abs(r["class_count_error"][c]) for r in rows])) for c in BEAT_CLASSES},
        pattern_proxy=summarize_patterns([r["pattern_proxy"] for r in rows]))


def run(cfg,h2_cfg,h4_cfg,m5_cfg,m6_cfg,project,out,commit):
    import torch
    from wfdb.processing import xqrs_detect
    from ecg_core.models.beat import H4BeatNet
    from ecg_core.models.beat_context import ContextBeatNet
    validate(cfg);validate_h4(h4_cfg)
    exp=Path(project)/"experiments";out=Path(out);out.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(cfg["cpu_threads"],os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True,warn_only=True)
    if device.type=="cuda":
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    identity=dict(config=cfg,git_commit=commit,packages=runtime_versions(),device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,channels=m6_cfg["channels"],
        source=URL,license="ODC Attribution v1.0",doi="10.13026/C2V30W",
        record_proxy_only=True,auto_confirm_allowed=False)
    state=dict(status="running",identity=identity,started_utc=utc())
    progress={t:dict(status="pending") for t in TASKS};files=set();task=None
    write_json(out/"run_manifest.json",state)
    def start(t):
        nonlocal task
        task=t;progress[t]=dict(status="running",started_utc=utc())
        write_json(out/"task_progress.json",progress);print("M7 START",t,flush=True)
    def done(t,names):
        files.update(names);progress[t].update(status="complete",completed_utc=utc(),
            artifact_sha256={f:hash_file(out/f) for f in names})
        write_json(out/"task_progress.json",progress);print("M7 DONE",t,flush=True)
    try:
        start(TASKS[0])
        prior,m5,manifest=prior_archive(exp,m5_cfg,h4_cfg)
        old=verify_cached_data(prior,manifest,h2_cfg)
        m6p,m6,sel=archive(exp,prior,m6_cfg,h4_cfg)
        ck=torch.load(m6p/"selected_model.pt",map_location="cpu",weights_only=True)
        if ck["identity"]!=m6["identity"] or ck["selection_sha256"]!=hash_file(m6p/"selection.json") or ck["variant"]!=sel["variant"]:
            raise ValueError("M6 checkpoint mismatch")
        arch=ck["variant"];base=ck["state_dict"];base_active=np.asarray(ck["active"],bool)
        if base_active.shape!=(K,) or not base_active[:3].all():raise ValueError("Unsupported prior target classes")
        m6model=ContextBeatNet(m6_cfg["channels"],arch!="local").to(device);m6model.load_state_dict(base)
        winner=m5["selection"]["selected"]["variant"]
        prev=torch.load(prior/f"{winner}_best.pt",map_location="cpu",weights_only=True)
        if prev["identity"]!=m5["identity"] or prev["active_train_classes"]!=m5["identity"]["active_train_classes"] or prev["variant"]!=winner:
            raise ValueError("M5 checkpoint mismatch")
        m5active=np.asarray([c in prev["active_train_classes"] for c in BEAT_CLASSES])
        m5model=H4BeatNet(h4_cfg["training"]["channels"],h4_cfg["training"]["embedding_dim"]).to(device)
        m5model.load_state_dict(prev["state_dict"]);m5mask=torch.as_tensor(m5active,dtype=torch.bool,device=device)
        def predict5(d):
            return infer_legacy(torch,m5model,d["x"],d["rr"],m5mask,cfg["batch_size"],device)[0]
        def predict6(d):
            return infer(torch,m6model,d,base_active,cfg,device,arch)
        split=split_inventory(cfg);identity.update(m5=dict(run=prior.name,metrics_sha256=hash_file(prior/"metrics.json")),
            m6=dict(run=m6p.name,metrics_sha256=hash_file(m6p/"metrics.json")),architecture=arch)
        write_json(out/"split_manifest.json",dict(splits=split,record_ids_only=True,patient_identity_verified=False,
            reserved_access_allowed=False,selection_uses_labels=False))
        identity["split_manifest_sha256"]=hash_file(out/"split_manifest.json")
        write_json(out/"run_manifest.json",state)
        done(TASKS[0],["split_manifest.json"])
        start(TASKS[1]);records={};parts={"train":[],"validation":[]};ledger=[];names=[]
        for s in parts:
            for rid in split[s]:
                print("M7 SVDB",len(ledger)+1,"/ 48",s,rid,flush=True)
                a,meta=read_source(rid);meta.update(split=s)
                d,_=features(a,a["ref"],rid,h4_cfg,True)
                if not len(d["y"]):raise ValueError("No complete reference crops")
                f=f"svdb_record_{rid}.npz";save_npz(out/f,**a);names.append(f)
                meta.update(cache=f,cache_sha256=hash_file(out/f),crop_counts=np.bincount(d["y"],minlength=K).tolist())
                records[rid]=(a,meta);parts[s].append(d);ledger.append(meta)
                write_json(out/"source_progress.json",dict(records=ledger,expected=48,reserved_accessed=0))
        data={s:concat(v) for s,v in parts.items()}
        support={s:audit_support(d,cfg) for s,d in data.items()}
        overlap=audit_overlap(records,old)
        audit=dict(records=ledger,support=support,overlap=overlap,source=URL,license=identity["license"],
            reserved_accessed=0,approved_research_scope_only=True)
        write_json(out/"source_audit.json",audit)
        if overlap["matches"] or not all(v["adequate"] for v in support.values()):
            raise ValueError("Dataset overlap screen or N/S/V support gate failed; audit preserved; no training")
        for s,d in data.items():
            f=f"svdb_{s}.npz";save_npz(out/f,**d);names.append(f)
        identity["source_audit_sha256"]=hash_file(out/"source_audit.json");write_json(out/"run_manifest.json",state)
        done(TASKS[1],names+["source_audit.json","source_progress.json"])
        start(TASKS[2]);val=data["validation"];baseline={};names=[]
        for tag,predict,act in (("m5",predict5,m5active),("m6",predict6,base_active)):
            p=predict(val);baseline[tag]=report(val["y"],p,act,val["record_id"])
            f=tag+"_svdb_validation.npz";probabilities_file(out/f,val,p);names.append(f)
        write_json(out/"frozen_baselines.json",baseline);done(TASKS[2],names+["frozen_baselines.json"])
        candidates=[]
        for t,v in zip(TASKS[3:6],VARIANTS,strict=True):
            start(t);candidates.append(fit(torch,base,base_active,arch,data["train"],old["train"],val,v,cfg,device,out,identity))
            done(t,[f"{v}_{s}" for s in ("best.pt","last.pt","history.json","validation.npz")])
        start(TASKS[6]);best=max(candidates,key=lambda z:z["objective"]);v=best["variant"]
        ck7=torch.load(out/f"{v}_best.pt",map_location="cpu",weights_only=True)
        if ck7["identity"]!=identity or ck7["epoch"]!=best["best_epoch"] or ck7["variant"]!=v or ck7["active"]!=best["active"]:
            raise ValueError("Selected checkpoint mismatch")
        model=ContextBeatNet(identity["channels"],arch!="local").to(device);model.load_state_dict(ck7["state_dict"])
        active=np.asarray(ck7["active"],bool)
        def predict7(d):return infer(torch,model,d,active,cfg,device,arch)
        p=predict7(val)
        with np.load(out/f"{v}_validation.npz",allow_pickle=False) as z:
            if not np.allclose(p,z["probabilities"],atol=1e-6,rtol=1e-5):raise ValueError("Selected validation replay mismatch")
        policy=select_gate(val["y"],p,cfg);policy["selection_scope"]=cfg["selection_scope"]
        selection=dict(selected=best,candidates=candidates,policy=policy,objective="SVDB development validation N/S/V macro-F1",
            selected_checkpoint_sha256=hash_file(out/f"{v}_best.pt"),automatic_promotion=False,
            no_reserved_selection=True,no_old_holdout_selection=True,patient_identity_verified=False)
        write_json(out/"selection.json",selection)
        atomic_torch_save(torch,dict(**ck7,selection_sha256=hash_file(out/"selection.json")),out/"selected_model.pt")
        chosen=report(val["y"],p,active,val["record_id"]);write_json(out/"selected_validation.json",chosen)
        done(TASKS[6],["selection.json","selected_model.pt","selected_validation.json"])
        start(TASKS[7]);details={};names=[];acts={"m5":m5active,"m6":base_active,"m7":active,"m7_review":active}
        for rid in split["validation"]:
            print("M7 cascade",rid,flush=True)
            a,meta=records[rid]
            centers=native_points(xqrs_detect(sig=a["raw"],fs=FS,verbose=False),len(a["raw"]))
            d,ids=features(a,centers,rid,h4_cfg,False)
            ps={"m5":predict5(d),"m6":predict6(d),"m7":predict7(d)}
            detail={};rows={}
            for tag in acts:
                rows[tag]=detected_rows(centers,ids,ps["m7" if tag=="m7_review" else tag],policy if tag=="m7_review" else None)
                detail[tag]=score_detected(a,rows[tag],acts[tag])
            f=f"cascade_{rid}.npz"
            q,rejected=reject_mask(ps["m7"],policy)
            save_npz(out/f,centers=centers,crop_indices=ids,m5=ps["m5"],m6=ps["m6"],m7=ps["m7"],
                     m7_calibrated=q,m7_referred=rejected)
            names.append(f);details[rid]=dict(artifact=f,methods=detail)
            write_json(out/"cascade_records.json",details)
        cascade={tag:pool_detected([v["methods"][tag] for v in details.values()],act) for tag,act in acts.items()}
        write_json(out/"cascade_summary.json",cascade);done(TASKS[7],names+["cascade_records.json","cascade_summary.json"])
        start(TASKS[8]);reg={};names=[]
        for s in ("validation","test"):
            d=old[s];p7=predict7(d);p6=predict6(d);p5=aligned_previous(prior,"selected",s,d)
            reg[s]={tag:report(d["y"],p,act,d["patient_group"]) for tag,p,act in
                    (("m5",p5,m5active),("m6",p6,base_active),("m7",p7,active))}
            f=f"mitdb_{s}_m7.npz";probabilities_file(out/f,d,p7);names.append(f)
        write_json(out/"mitdb_regression.json",reg);done(TASKS[8],names+["mitdb_regression.json"])
        start(TASKS[9])
        digest=dict(research_only=True,automatic_promotion=False,source_support=support,reserved_records=30,
            reserved_accessed=0,record_proxy_only=True,overlap_screen=overlap,candidates=candidates,selection=selection,
            validation_oracle={**{k:v["overall"] for k,v in baseline.items()},"m7":chosen["overall"]},
            validation_detected=cascade,
            exposed_mitdb_regression={s:{k:v["overall"] for k,v in z.items()} for s,z in reg.items()},
            limitations=["No verified patient identity or cross-corpus independence","SVDB validation used in tuning",
                "No reserved retrieval or performance claim","XQRS only, oracle training not detected-center training",
                "Pattern proxies derived from mapped beat labels; not clinical events","Gate uses development validation only"])
        write_json(out/"review_digest.json",digest);done(TASKS[9],["review_digest.json"])
        files.add("task_progress.json")
        metrics=dict(status="complete",identity=identity,selection=selection,digest=digest,task_status=progress,
                     artifact_sha256={f:hash_file(out/f) for f in sorted(files)})
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state)
        print("M7_SVDB_TRANSFER_READY_FOR_REVIEW",out,flush=True);return metrics
    except Exception as e:
        if task:progress[task].update(status="failed",error=f"{type(e).__name__}: {e}")
        write_json(out/"task_progress.json",progress);state.update(status="failed",failed_task=task,error=str(e))
        write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","h2-config","h4-config","m5-config","m6-config","project","run-dir"):p.add_argument("--"+k,required=True)
    a=p.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.h2_config),read(a.h4_config),read(a.m5_config),read(a.m6_config),a.project,a.run_dir,commit)


if __name__=="__main__":main()
