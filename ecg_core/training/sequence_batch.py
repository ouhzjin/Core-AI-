"""M8B: offline, detected-stream temporal H4/H8 heads, research proxies only.

No held-reserve retrieval, no new test exposure, no clinical event labels.
Annotation scope is used for training/evaluation only, never decoder inputs.
"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import resample_poly

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.data.contracts import SampleMap
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.evaluation.patterns import KINDS, make_stream, detect_patterns, match_pattern_events, score_events, summarize
from ecg_core.evaluation.qrs import match_beats
from ecg_core.training.alignment_batch import score_map, M7_REQUIRED
from ecg_core.training.h3_batch import read, utc
from ecg_core.training.h4_context_batch import infer
from ecg_core.training.h4_long_upgrade import save_npz
from ecg_core.training.long_cascade import native_points, decode_h2_native
from ecg_core.training.qrs import infer_record
from ecg_core.training.quality import atomic_torch_save, ckpt_model, runtime_versions
from ecg_core.training.svdb_transfer import FS, LENGTH, K, split_inventory, features, detected_rows, score_detected, pool_detected
from scripts.workbench import verify_run

VARIANTS=("event_only","joint","joint_probability_only")
TASKS=("01_verify_frozen_chain","02_rebuild_detected_sequences","03_replay_baseline",
       "04_event_only","05_joint","06_joint_probability_only","07_validation_comparison",
       "08_freeze_and_review_candidates","09_review_digest")
RULE=dict(source_fs_hz=FS,max_adjacent_rr_seconds=3.,min_periodic_anchors=3)
M8A_REQUIRED=("selection.json","selected_beat_model.pt","selected_cascade.json","review_digest.json",
              "source_verification.json","task_progress.json","detector_selection.json")
D=K+8+13


def validate(c):
    if (c["purpose"]!="svdb_development_temporal_heads" or c["variants"]!=list(VARIANTS)
        or c["selection_scope"]!="same_exposed_svdb_development_validation_only" or c["seed"]!=20261225
        or not 1<=c["epochs"]<=40 or not 32<=c["draws_per_epoch"]<=4096
        or not 2<=c["batch_size"]<=64 or (c["window_beats"],c["stride_beats"])!=(128,64)
        or not 16<=c["channels"]<=128 or not 1<=c["cpu_threads"]<=16
        or not 0<c["learning_rate"]<=.001 or not 0<=c["weight_decay"]<=.1
        or not 0<c["event_loss_weight"]<=2 or not 1<=c["max_positive_weight"]<=16
        or c["thresholds"]!=[0.,.15,.3,.45,.6,.75]
        or not 0<c["minimum_event_f1_gain"]<=.05 or not all(0<=c[k]<=.05 for k in
            ("max_class_f1_drop","max_macro_f1_drop","max_event_recall_drop"))):
        raise ValueError("Unexpected M8B protocol")


def sequence_input(d,p):
    """Signal-derived frozen probabilities, RR and morphology; no labels/record ID."""
    f=np.concatenate([p,d["rr"],d["context"]],axis=1).astype(np.float32)
    if f.shape!=(len(p),D) or p.shape!=(len(p),K) or not np.isfinite(f).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError("Bad sequence input")
    return f


def supervision(a,centers,ids):
    """Map only one-to-one reference matches; unknown and unmatched are NOT negatives."""
    target,support=score_map(a,centers,ids)
    valid=a["valid"];ref={int(v):BEAT_CLASSES[int(y)] for v,y in zip(a["ref"],a["y"],strict=True) if valid[v]}
    scoped=centers[valid[centers]]
    match=match_beats(ref,scoped,FS,50);mapping={q:r for r,q in match.pairs}
    truth=detect_patterns(make_stream(np.asarray(sorted(ref),np.int64),valid,{r:(c,1.) for r,c in ref.items()}),valid,RULE)
    memberships={r:np.zeros(len(KINDS),np.float32) for r in ref}
    for e in truth:
        k=KINDS.index(e["kind"])
        for r in e["member_samples"]:memberships[r][k]=1
    y=np.zeros((len(ids),len(KINDS)),np.float32)
    known=(target>=0)&(target<3)
    for i in np.flatnonzero(known):y[i]=memberships[mapping[int(centers[ids[i]])]]
    return target,y,known,support


def windows(centers,ids,width=128,stride=64):
    """Split at missing crops or observed RR >3s. No annotation masks."""
    p=centers[ids]
    if np.any(np.diff(centers)<=0) or np.any(np.diff(ids)<=0):raise ValueError("Unordered sequence")
    boundaries=np.flatnonzero((np.diff(p)>3*FS)|(np.diff(ids)!=1))+1
    out=[]
    for a,b in zip(np.r_[0,boundaries],np.r_[boundaries,len(ids)],strict=True):
        if b<=a:continue
        for start in range(int(a),int(b),stride):
            end=min(start+width,int(b));out.append((start,end))
            if end==b:break
    return out


def tensors(records,c):
    """Build padded windows and explicit training masks, independent by record."""
    X=[];P=[];Y=[];E=[];M=[];V=[];index=[]
    w=c["window_beats"]
    for rid,r in records.items():
        for a,b in windows(r["centers"],r["ids"],w,c["stride_beats"]):
            n=b-a;x=np.zeros((w,D),np.float32);p=np.full((w,K),1/K,np.float32)
            y=np.full(w,-1,np.int64);e=np.zeros((w,len(KINDS)),np.float32);m=np.zeros(w,bool);v=np.zeros(w,bool)
            x[:n]=r["x"][a:b];p[:n]=r["p"][a:b];y[:n]=r["target"][a:b];e[:n]=r["membership"][a:b];m[:n]=r["known"][a:b];v[:n]=True
            X.append(x);P.append(p);Y.append(y);E.append(e);M.append(m);V.append(v);index.append((rid,a,b))
    if not X:raise ValueError("No observed sequence windows")
    return tuple(np.stack(i) for i in (X,P,Y,E,M,V)),index


def loss(torch,model,arr,active,posweight,beatweight,c,variant):
    import torch.nn.functional as F
    x,p,y,e,m,v=arr
    if variant=="joint_probability_only":x=x.clone();x[:,:,K:]=0
    logits,ev=model(x,p,v,active)
    loss_e=F.binary_cross_entropy_with_logits(ev,e,pos_weight=posweight,reduction="none")
    le=(loss_e*m[:,:,None]).sum()/(m.sum().clamp_min(1)*len(KINDS))
    good=(y>=0)&v&active[y.clamp_min(0)]
    lb=F.cross_entropy(logits[good],y[good],weight=beatweight) if good.any() else logits.sum()*0
    return le if variant=="event_only" else lb+c["event_loss_weight"]*le


def predict(torch,model,pack,index,records,c,device,active,variant):
    model.eval();sums={rid:(np.zeros_like(r["p"],dtype=np.float64),np.zeros((len(r["p"]),len(KINDS))),np.zeros(len(r["p"]))) for rid,r in records.items()}
    with torch.inference_mode():
        for i in range(0,len(index),c["batch_size"]):
            j=slice(i,i+c["batch_size"]);x,p,_,_,_,v=(torch.as_tensor(z[j],device=device) for z in pack)
            if variant=="joint_probability_only":x=x.clone();x[:,:,K:]=0
            q,e=model(x,p,v,active);q=torch.softmax(q,-1).cpu().numpy();e=torch.sigmoid(e).cpu().numpy()
            for k,(rid,a,b) in enumerate(index[j]):
                n=b-a;w=np.minimum(np.arange(1,n+1),np.arange(n,0,-1)).clip(1,32)
                s,t,count=sums[rid];s[a:b]+=q[k,:n]*w[:,None];t[a:b]+=e[k,:n]*w[:,None];count[a:b]+=w
    out={}
    for rid,(q,e,n) in sums.items():
        if np.any(n==0):raise ValueError("Uncovered observed center")
        p0=records[rid]["p"]
        q=(q/n[:,None]).astype(np.float32) if variant!="event_only" else p0.copy()
        e=(e/n[:,None]).astype(np.float32)
        if not np.isfinite(q).all() or not np.isfinite(e).all():raise ValueError("Nonfinite sequence inference")
        out[rid]=(q,e)
    return out


def fit(torch,train,val,records,c,device,active,variant,out,identity):
    from ecg_core.models.sequence import SequenceHeads
    torch.manual_seed(c["seed"]);rng=np.random.default_rng(c["seed"])
    model=SequenceHeads(D,c["channels"],K,len(KINDS),variant!="event_only").to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"])
    # Compute weights on unique fitting centers, not overlap-duplicated windows.
    target=np.concatenate([r["target"] for r in records.values()]);target=target[target>=0]
    y=np.concatenate([r["membership"][r["known"]] for r in records.values()])
    pos=y.sum(0);pw=np.clip((len(y)-pos)/np.maximum(pos,1),1,c["max_positive_weight"])
    counts=np.bincount(target,minlength=K);bw=np.clip(np.sqrt(max(counts)/np.maximum(counts,1)),1,8)
    pw=torch.as_tensor(pw,dtype=torch.float32,device=device);bw=torch.as_tensor(bw,dtype=torch.float32,device=device)
    rare=((train[2]==1)|(train[2]==2)).sum(1)>0;events=(train[3].sum((1,2))>0)
    weights=1.+rare.astype(float)+2.*events.astype(float);weights/=weights.sum()
    def batch(pack,ix):return tuple(torch.as_tensor(a[ix],device=device) for a in pack)
    best=float("inf");hist=[]
    for ep in range(1,c["epochs"]+1):
        model.train();draw=rng.choice(len(train[0]),size=c["draws_per_epoch"],replace=True,p=weights);tr=[]
        for i in range(0,len(draw),c["batch_size"]):
            opt.zero_grad(set_to_none=True);l=loss(torch,model,batch(train,draw[i:i+c["batch_size"]]),active,pw,bw,c,variant)
            if not torch.isfinite(l):raise ValueError("Nonfinite training loss")
            l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();tr.append(float(l.detach().cpu()))
        model.eval();vl=[]
        with torch.inference_mode():
            for i in range(0,len(val[0]),c["batch_size"]):
                l=loss(torch,model,batch(val,slice(i,i+c["batch_size"])),active,pw,bw,c,variant);vl.append(float(l.cpu()))
        score=float(np.mean(vl))
        if not np.isfinite(score):raise ValueError("Nonfinite validation loss")
        hist.append(dict(epoch=ep,train_loss=float(np.mean(tr)),validation_window_loss=score))
        ck=dict(state_dict=ckpt_model(model),variant=variant,identity=identity,epoch=ep)
        atomic_torch_save(torch,ck,out/f"{variant}_last.pt")
        if score<best:
            best=score;atomic_torch_save(torch,ck,out/f"{variant}_best.pt")
        write_json(out/f"{variant}_history.json",hist)
        print(f"M8B {variant} epoch {ep}/{c['epochs']} train={hist[-1]['train_loss']:.5f} validation={score:.5f}",flush=True)
    ck=torch.load(out/f"{variant}_best.pt",map_location="cpu",weights_only=True)
    if ck["identity"]!=identity or ck["variant"]!=variant:raise ValueError("Head checkpoint identity mismatch")
    model.load_state_dict(ck["state_dict"])
    return model,ck["epoch"]


def pattern_evidence(a,centers,ids,p,event_p,scoped):
    """Operational evidence is signal-only; reference scope is a separate scoring view."""
    mask=a["valid"] if scoped else np.ones(len(a["raw"]),bool)
    rows=detected_rows(centers,ids,p)
    rows=[r for r in rows if mask[r["source_sample"]]]
    cls={r["source_sample"]:(r["class_label"],max(r["class_probabilities"]) if r["class_probabilities"] else None) for r in rows}
    pred=detect_patterns(make_stream(np.asarray(sorted(cls),np.int64),mask,cls),mask,RULE)
    lookup={int(centers[i]):z for i,z in zip(ids,event_p,strict=True)} if event_p is not None else {}
    for e in pred:
        k=KINDS.index(e["kind"]);values=[float(lookup[v][k]) for v in e["member_samples"] if v in lookup]
        e["membership_score"]=float(np.mean(values)) if len(values)==len(e["member_samples"]) else None
        e["auto_confirm_allowed"]=False
    if not scoped:return pred,None,None
    ref={int(v):BEAT_CLASSES[int(y)] for v,y in zip(a["ref"],a["y"],strict=True) if mask[v]}
    truth=detect_patterns(make_stream(np.asarray(sorted(ref),np.int64),mask,{r:(c,1.) for r,c in ref.items()}),mask,RULE)
    m=match_beats(ref,cls,FS,50);mapping={q:r for r,q in m.pairs}
    return pred,truth,mapping


def retain(events,threshold):
    return [e for e in events if threshold==0 or (e["membership_score"] is not None and e["membership_score"]>=threshold)]


def evaluate(data,records,pred,active,thresholds):
    rows={};proxies={str(t):[] for t in thresholds};detail={}
    for rid,r in records.items():
        a=data[rid];p,e=pred[rid];rows[rid]=score_detected(a,detected_rows(r["centers"],r["ids"],p),active)
        cand,truth,mapping=pattern_evidence(a,r["centers"],r["ids"],p,e,True)
        detail[rid]={}
        for t in thresholds:
            kept=retain(cand,t);s=score_events(truth,kept,match_pattern_events(truth,kept,mapping,"exact_evidence"))
            proxies[str(t)].append(s);detail[rid][str(t)]=s
    agg=pool_detected(list(rows.values()),active)
    result={str(t):summarize(proxies[str(t)]) for t in thresholds}
    if result[str(thresholds[0])]!=agg["pattern_proxy"]:raise ValueError("Pattern scoring parity failure")
    return dict(cascade=agg,pattern_thresholds=result,records=rows,pattern_by_record=detail)


def choose(reports,c):
    base=reports["frozen_m8a"];bc=base["cascade"]["classes"];b=base["pattern_thresholds"]["0.0"]["micro"]
    if b["f1"] is None or b["recall"] is None:raise ValueError("No baseline proxy support")
    best=dict(variant="frozen_m8a",threshold=0.,event_f1=b["f1"]);trials=[]
    for tag,report in reports.items():
        if tag=="frozen_m8a":continue
        cl=report["cascade"]["classes"]
        for t,s in report["pattern_thresholds"].items():
            m=s["micro"];reasons=[]
            if cl["macro_f1_reference_present"]<bc["macro_f1_reference_present"]-c["max_macro_f1_drop"]:reasons.append("macro_f1")
            for k in ("N","S","V"):
                if cl["per_class"][k]["f1"] is None or bc["per_class"][k]["f1"] is None or cl["per_class"][k]["f1"]<bc["per_class"][k]["f1"]-c["max_class_f1_drop"]:reasons.append(k+"_f1")
            if m["recall"] is None or m["recall"]<b["recall"]-c["max_event_recall_drop"]:reasons.append("event_recall")
            if m["f1"] is None or m["f1"]<b["f1"]+c["minimum_event_f1_gain"]:reasons.append("event_gain")
            row=dict(variant=tag,threshold=float(t),event_f1=m["f1"],eligible=not reasons,reasons=reasons);trials.append(row)
            if not reasons and m["f1"]>best["event_f1"]:best={k:row[k] for k in ("variant","threshold","event_f1")}
    return dict(selected=best,trials=trials,automatic_promotion=False,scope=c["selection_scope"])


def run(c,m7cfg,m8cfg,h2cfg,h4cfg,project,out,commit):
    import torch
    from ecg_core.models.qrs import H2QRSNet
    from ecg_core.models.beat_context import ContextBeatNet
    validate(c);out=Path(out);out.mkdir(parents=True,exist_ok=False);exp=Path(project)/"experiments"
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(c["cpu_threads"],os.cpu_count() or 1));torch.use_deterministic_algorithms(True,warn_only=True)
    if device.type=="cuda":torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    identity=dict(config=c,git_commit=commit,packages=runtime_versions(),device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
                  reserved_accessed=0,record_proxy_only=True,auto_confirm_allowed=False)
    state=dict(status="running",identity=identity,started_utc=utc());progress={t:dict(status="pending") for t in TASKS};files=set();task=None
    write_json(out/"run_manifest.json",state)
    def start(t):
        nonlocal task
        task=t;progress[t]=dict(status="running",started_utc=utc());write_json(out/"task_progress.json",progress);print("M8B START",t,flush=True)
    def done(t,names):
        files.update(names);progress[t].update(status="complete",completed_utc=utc(),artifact_sha256={f:hash_file(out/f) for f in names})
        write_json(out/"task_progress.json",progress);print("M8B DONE",t,flush=True)
    try:
        start(TASKS[0]);split=split_inventory(m7cfg)
        def archive(prefix,required):
            paths=list(exp.glob(prefix+"*"))
            if len(paths)!=1:raise ValueError("Exactly one archive required: "+prefix)
            status,why=verify_run(paths[0],required)
            if status!="verified":raise ValueError(why)
            return paths[0],read(paths[0]/"metrics.json")
        m7,m7m=archive("m7_svdb_transfer_",M7_REQUIRED)
        m8,m8m=archive("m8a_alignment_",M8A_REQUIRED+tuple(f"selected_{r}.npz" for r in split["validation"]))
        audit=read(m7/"source_audit.json");select=read(m8/"selection.json");old=read(m8/"selected_cascade.json")
        if (m7m["identity"]["config"]!=m7cfg or m8m["identity"]["config"]!=m8cfg
            or m8m["identity"]["m7"]!=dict(run=m7.name,metrics_sha256=hash_file(m7/"metrics.json"))
            or m8m["identity"]["split_manifest_sha256"]!=hash_file(m7/"split_manifest.json")
            or m8m["selection"]!=select or read(m7/"split_manifest.json")["splits"]!=split
            or audit["reserved_accessed"]!=0 or m8m["identity"]["reserved_accessed"]!=0 or audit["overlap"]["matches"]
            or set(r["record_id"] for r in audit["records"])!=set(split["train"]+split["validation"])):
            raise ValueError("Frozen source, split or selection mismatch")
        ck=torch.load(m8/"selected_beat_model.pt",map_location="cpu",weights_only=True)
        if ck["identity"]!=m8m["identity"] or ck["selection_sha256"]!=hash_file(m8/"selection.json"):raise ValueError("Frozen H4 checkpoint mismatch")
        arch=ck["architecture"];active=np.asarray(ck["active"],bool);am=torch.as_tensor(active,device=device)
        h4=ContextBeatNet(m8m["identity"]["channels"],arch!="local").to(device);h4.load_state_dict(ck["state_dict"])
        detector=select["detector"]["detector"];h2=None
        if detector in ("adapted_h2","frozen_h2"):
            if "selected_qrs_model.pt" not in m8m["artifact_sha256"]:raise ValueError("Missing pinned detector")
            qck=torch.load(m8/"selected_qrs_model.pt",map_location="cpu",weights_only=True)
            if qck["identity"]!=m8m["identity"]:raise ValueError("Frozen QRS identity mismatch")
            if detector=="adapted_h2" and (qck["epoch"]!=select["detector"]["adapted_best_epoch"] or qck["threshold"]!=select["detector"]["adapted_threshold"]):raise ValueError("Frozen QRS selection mismatch")
            h2=H2QRSNet(h2cfg["training"]["channels"]).to(device);h2.load_state_dict(qck["state_dict"]);threshold=qck["threshold"]
        elif detector not in ("native_xqrs","work_xqrs"):raise ValueError("Unknown pinned detector")
        identity.update(m7=dict(run=m7.name,metrics_sha256=hash_file(m7/"metrics.json")),
            m8a=dict(run=m8.name,metrics_sha256=hash_file(m8/"metrics.json")),detector=detector,
            architecture=arch,active=active.tolist(),event_kinds=list(KINDS),split_manifest_sha256=hash_file(m7/"split_manifest.json"))
        write_json(out/"run_manifest.json",state);write_json(out/"source_verification.json",identity);done(TASKS[0],["source_verification.json"])
        start(TASKS[1]);data={};records={"train":{},"validation":{}};replay={}
        for src in audit["records"]:
            rid=src["record_id"];name="svdb_record_"+rid+".npz"
            if rid in split["reserved"] or src["cache"]!=name or hash_file(m7/name)!=src["cache_sha256"]:raise ValueError("Source cache mismatch")
            with np.load(m7/name,allow_pickle=False) as z:a={k:z[k] for k in z.files}
            if len(a["raw"])!=LENGTH or hashlib.sha256(a["raw"].astype("<f4").tobytes()).hexdigest()!=src["signal_sha256"]:raise ValueError("Native waveform mismatch")
            s="train" if rid in split["train"] else "validation"
            if s=="validation":
                with np.load(m8/f"selected_{rid}.npz",allow_pickle=False) as z:centers=z["centers"];oldids=z["crop_indices"];oldp=z["probabilities"]
            elif detector=="native_xqrs":
                from wfdb.processing import xqrs_detect
                centers=native_points(xqrs_detect(sig=a["raw"],fs=FS,verbose=False),LENGTH)
            else:
                work=resample_poly(a["raw"],125,64).astype(np.float32)
                if detector=="work_xqrs":
                    from wfdb.processing import xqrs_detect
                    mapper=SampleMap(FS,250);centers=np.asarray(sorted({mapper.target_to_source(int(v)) for v in xqrs_detect(sig=work,fs=250,verbose=False) if 0<=mapper.target_to_source(int(v))<LENGTH}),np.int64)
                else:centers=np.asarray(decode_h2_native(infer_record(torch,h2,dict(work=work),h2cfg,device),threshold,h2cfg["refractory_ms"],LENGTH,fs=FS),np.int64)
            d,ids=features(a,centers,rid,h4cfg,False);p=infer(torch,h4,d,active,m8cfg,device,arch)
            if s=="validation":
                if not np.array_equal(ids,oldids) or p.shape!=oldp.shape or not np.allclose(p,oldp,atol=2e-4,rtol=2e-4):raise ValueError("Frozen H4 validation probability replay mismatch")
                replay[rid]=dict(max_abs_probability_error=float(np.max(np.abs(p-oldp))) if len(p) else 0.,argmax_mismatch=int(np.sum(p.argmax(1)!=oldp.argmax(1))))
                p=oldp
            target,y,known,support=supervision(a,centers,ids)
            records[s][rid]=dict(centers=centers,ids=ids,p=p,x=sequence_input(d,p),target=target,membership=y,known=known,support=support)
            if s=="validation":data[rid]=a
            print("M8B cached sequence",s,rid,len(ids),flush=True)
        train,ti=tensors(records["train"],c);val,vi=tensors(records["validation"],c)
        def support(s):
            rr=list(records[s].values());t=np.concatenate([r["target"] for r in rr]);y=np.concatenate([r["membership"][r["known"]] for r in rr])
            return dict(records=len(rr),observed=len(t),matched=int((t>=0).sum()),scored_unmatched=int((t==-1).sum()),unknown=int((t==-2).sum()),
                reference_support=np.sum([r["support"] for r in rr],axis=0).tolist(),known_event_membership=int(len(y)),positive_membership=dict(zip(KINDS,y.sum(0).astype(int).tolist())))
        audit2=dict(support={s:support(s) for s in records},windows=dict(train=len(ti),validation=len(vi)),replay=replay,reference_mask_in_features=False)
        write_json(out/"sequence_support.json",audit2);done(TASKS[1],["sequence_support.json"])
        start(TASKS[2]);predictions={"frozen_m8a":{rid:(r["p"],None) for rid,r in records["validation"].items()}}
        base=evaluate(data,records["validation"],predictions["frozen_m8a"],active,[0.])
        if base["cascade"]!=old["aggregate"]["raw"]:raise ValueError("M8A complete cascade replay differs")
        write_json(out/"baseline_replay.json",base);done(TASKS[2],["baseline_replay.json"])
        reports={"frozen_m8a":base};epochs={}
        for t,variant in zip(TASKS[3:6],VARIANTS,strict=True):
            start(t);model,ep=fit(torch,train,val,records["train"],c,device,am,variant,out,identity);epochs[variant]=ep
            predictions[variant]=predict(torch,model,val,vi,records["validation"],c,device,am,variant)
            payload={}
            for rid,(p,e) in predictions[variant].items():payload.update({rid+"_probabilities":p,rid+"_membership":e})
            save_npz(out/f"{variant}_validation.npz",**payload)
            done(t,[f"{variant}_{f}" for f in ("best.pt","last.pt","history.json","validation.npz")])
        start(TASKS[6])
        for variant in VARIANTS:
            reports[variant]=evaluate(data,records["validation"],predictions[variant],active,c["thresholds"])
            write_json(out/f"{variant}_comparison.json",reports[variant])
        selection=choose(reports,c);selection["best_epochs"]=epochs
        write_json(out/"selection.json",selection)
        done(TASKS[6],["selection.json"]+[f"{v}_comparison.json" for v in VARIANTS])
        start(TASKS[7]);picked=selection["selected"];tag=picked["variant"];threshold=picked["threshold"];evidence={};names=[]
        for rid,r in records["validation"].items():
            p,e=predictions[tag][rid];cand,_,_=pattern_evidence(data[rid],r["centers"],r["ids"],p,e,False)
            for item in cand:
                item["passes_research_gate"]=bool(threshold==0 or (item["membership_score"] is not None and item["membership_score"]>=threshold))
                item["requires_review"]=True
            evidence[rid]=dict(source_fs_hz=FS,observed_centers=len(r["centers"]),candidates=cand,retained=sum(v["passes_research_gate"] for v in cand),
                referred=sum(not v["passes_research_gate"] for v in cand),reference_mask_used=False)
            name=f"selected_{rid}.npz";save_npz(out/name,centers=r["centers"],crop_indices=r["ids"],probabilities=p,
                membership=e if e is not None else np.empty((len(p),0),np.float32));names.append(name)
        write_json(out/"signal_only_candidates.json",evidence)
        done(TASKS[7],names+["signal_only_candidates.json"])
        start(TASKS[8])
        digest=dict(research_only=True,reserved_accessed=0,selection=selection,sequence_support=audit2,
            comparison={v:dict(cascade=r["cascade"],pattern_thresholds=r["pattern_thresholds"]) for v,r in reports.items()},
            signal_only_counts={r:{k:v[k] for k in ("observed_centers","retained","referred")} for r,v in evidence.items()},
            limitations=["Same exposed SVDB record-proxy development split, no independent validation",
                "H8 targets derived from coarse reference beat sequences, not clinical event annotations",
                "Offline bidirectional windows; candidate membership scores not calibrated probabilities",
                "H2 fixed; validation centers replayed from M8A; no H1/H3/AF validation in this batch",
                "All candidates require review; no automatic promotion; 30 reserved records not accessed"])
        write_json(out/"review_digest.json",digest);done(TASKS[8],["review_digest.json"])
        files.add("task_progress.json");metrics=dict(status="complete",identity=identity,selection=selection,digest=digest,task_status=progress,
            artifact_sha256={f:hash_file(out/f) for f in sorted(files)})
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),metrics_sha256=hash_file(out/"metrics.json"));write_json(out/"run_manifest.json",state)
        print("M8B_SEQUENCE_READY_FOR_REVIEW",out,flush=True);return metrics
    except Exception as ex:
        if task:progress[task].update(status="failed",error=f"{type(ex).__name__}: {ex}")
        write_json(out/"task_progress.json",progress);state.update(status="failed",failed_task=task,error=str(ex));write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","m7-config","m8a-config","h2-config","h4-config","project","run-dir"):p.add_argument("--"+k,required=True)
    a=p.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.m7_config),read(a.m8a_config),read(a.h2_config),read(a.h4_config),a.project,a.run_dir,commit)


if __name__=="__main__":main()
