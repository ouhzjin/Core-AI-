"""Long research batch: grouped OOF ablations, safe reject policy, frozen cascade.

All label-driven choices use only original MITDB train groups; exposed validation,
test and INCART are descriptive regression after selection, never training/tuning.
"""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ecg_core.data import mitdb_qrs
from ecg_core.data.beat_context import context_features, FEATURE_NAMES
from ecg_core.data.butqdb import hash_file, retry, write_json
from ecg_core.data.contracts import to_mv
from ecg_core.data.labels import BEAT_CLASSES, MITDB_MAP, mitdb_patient_group
from ecg_core.evaluation.beat import classification_metrics, summarize_counts
from ecg_core.training.beat import infer as infer_legacy
from ecg_core.training.h3_batch import read, utc
from ecg_core.training.h4_long_upgrade import weights_for, save_npz, selection_score, pooled
from ecg_core.training.long_cascade import (input_archive, crop_features, native_points,
    score_cascade, coarse_stats, record_patterns)
from ecg_core.training.quality import atomic_torch_save, ckpt_model, runtime_versions
from scripts.workbench import verify_run

K=len(BEAT_CLASSES)
VARIANTS=("local","template","context","context_hard")
TASKS=("01_verify_sources_and_context","02_group_folds",
       "03_local_oof","04_template_oof","05_context_oof","06_hard_negative_oof",
       "07_freeze_selection_and_review_gate","08_refit_selected",
       "09_internal_regression","10_signal_stress","11_external_cascade","12_review_digest")
PRIOR_REQUIRED=("task_progress.json","source_verification.json","dataset_manifest.json",
    "dataset_train.npz","dataset_validation.npz","dataset_test.npz",
    "weighted_ce_history.json","weighted_ce_best.pt","weighted_ce_last.pt",
    "balanced_augmented_history.json","balanced_augmented_best.pt","balanced_augmented_last.pt",
    "selection.json","internal_comparison.json","external_comparison.json","external_records.json",
    "legacy_validation_predictions.npz","legacy_test_predictions.npz",
    "selected_validation_predictions.npz","selected_test_predictions.npz")


def validate(cfg):
    if (cfg["purpose"]!="patient_group_oof_context_hard_negative_research"
            or cfg["variants"]!=list(VARIANTS) or cfg["folds"]!=3
            or cfg["selection_scope"]!="original_train_group_oof_only"
            or cfg["external_scope"]!="previously_exposed_incart_fixed_regression_only"
            or cfg["stress"]!=["amplitude_065","noise_003mv","polarity_inverted"]):
        raise ValueError("Invalid frozen batch scope")
    if not (1<=cfg["fold_epochs"]<=50 and 1<=cfg["refit_epochs"]<=50
            and 2<=cfg["batch_size"]<=256 and 1<=cfg["draws_per_epoch"]<=100000
            and 1<=cfg["hard_mining_every"]<=10 and 0<=cfg["hard_fraction"]<=.5
            and cfg["hard_top_per_class"]>=1 and 1<=cfg["max_class_weight"]<=16
            and 8<=cfg["channels"]<=64 and 1<=cfg["cpu_threads"]<=16
            and 0<cfg["learning_rate"]<=.01 and 0<=cfg["weight_decay"]<=.1
            and 0<cfg["gate_min_precision"]<=1 and 0<cfg["gate_min_recall"]<=1
            and all(.1<=t<=5 for t in cfg["temperature_grid"])
            and all(0<=t<=1 for t in cfg["gate_grid"])):
        raise ValueError("Invalid batch training config")
    if not cfg["temperature_grid"] or not cfg["gate_grid"]:
        raise ValueError("Missing selection grid")


def prior_archive(exp, prior_cfg, h4_cfg):
    dirs=sorted(p for p in exp.glob("m5_h4_upgrade_*") if p.is_dir())
    if len(dirs)!=1:raise ValueError("Exactly one previous complete H4 upgrade required")
    p=dirs[0];s,n=verify_run(p,PRIOR_REQUIRED)
    if s!="verified":raise ValueError("Previous H4 integrity: "+n)
    m=read(p/"metrics.json");sel=read(p/"selection.json");d=read(p/"dataset_manifest.json")
    if (m["identity"]["config"]!=prior_cfg or m["identity"]["h4_input"]!=h4_cfg
            or d["status"]!="complete" or m["selection"]!=sel
            or hash_file(p/"dataset_manifest.json")!=m["identity"]["dataset_manifest_sha256"]
            or not sel["no_test_selection"] or sel["automatic_promotion"]
            or hash_file(p/f"{sel['selected']['variant']}_best.pt")!=sel["selected_checkpoint_sha256"]):
        raise ValueError("Prior identity mismatch")
    return p,m,d


def verify_cached_data(p,manifest,h2_cfg):
    """No new download of MITDB and no cross-record context or patient features."""
    mapping=mitdb_qrs.validate_config(h2_cfg)
    if (manifest["split_sha256"]!=mitdb_qrs.split_digest(h2_cfg)
            or manifest["source_config"]!=dict(h2_cfg,seconds_per_record=1800)
            or manifest["class_order"]!=list(BEAT_CLASSES)):
        raise ValueError("Frozen dataset protocol changed")
    data={};groups=[]
    for s in mitdb_qrs.SPLITS:
        fname=p/f"dataset_{s}.npz"
        if hash_file(fname)!=manifest["splits"][s]["sha256"]:raise ValueError("Dataset hash mismatch")
        with np.load(fname,allow_pickle=False) as z:d={k:z[k] for k in z.files}
        n=len(d["y"])
        if (d["x"].shape!=(n,200) or d["rr"].shape!=(n,8)
            or any(d[k].shape!=(n,) for k in ("source_sample","record_id","patient_group","crop_valid_fraction","y"))
            or d["y"].dtype.kind not in "iu" or not np.isin(d["y"],np.arange(K)).all()
            or not np.isfinite(d["crop_valid_fraction"]).all()
            or np.any((d["crop_valid_fraction"]<0)|(d["crop_valid_fraction"]>1))
            or np.any((d["source_sample"]<0)|(d["source_sample"]>=648000))
            or n!=manifest["splits"][s]["beats"] or np.bincount(d["y"],minlength=K).tolist()!=manifest["splits"][s]["counts"]):
            raise ValueError("Cache sample or label contract changed")
        for rid in np.unique(d["record_id"]):
            k=d["record_id"]==rid
            if str(rid) in h2_cfg["excluded_records"] or mapping[mitdb_qrs.group(str(rid))]!=s or set(d["patient_group"][k])!={mitdb_patient_group(str(rid))}:
                raise ValueError("Cache split mismatch")
        g=set(d["patient_group"]);groups.append(g)
        if g!=set(manifest["splits"][s]["groups"]):raise ValueError("Group inventory mismatch")
        d["context"]=context_features(d["x"],d["rr"],d["source_sample"],d["record_id"],360,
                                       d["crop_valid_fraction"]>=1)
        data[s]=d
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError("Patient leakage")
    return data


def group_folds(y,groups,seed,folds=3):
    """Deterministically balance N/S/V counts across complete train-only groups."""
    y=np.asarray(y);groups=np.asarray(groups)
    ids=np.unique(groups)
    if len(ids)<folds*2:raise ValueError("Insufficient groups for cross-validation")
    counts=np.array([np.bincount(y[groups==g],minlength=K) for g in ids])
    if np.any(np.sum(counts[:,:3]>0,axis=0)<folds):raise ValueError("Cannot support N/S/V in every held fold")
    target=counts[:,:3].sum(0)/folds;rng=np.random.default_rng(seed)
    best=None;best_score=float("inf")
    for _ in range(2048):
        perm=rng.permutation(len(ids));parts=np.array_split(perm,folds)
        stats=np.stack([counts[a,:3].sum(0) for a in parts])
        if np.any(stats==0) or np.any(stats>=counts[:,:3].sum(0)):continue
        score=float(np.sum(((stats-target)/target)**2))
        if score<best_score:best_score=score;best=parts
    if best is None:raise ValueError("No supported deterministic patient assignment")
    fold=np.full(len(y),-1,dtype=np.int64)
    rows=[]
    for f,ix in enumerate(best):
        hold=np.isin(groups,ids[ix]);fold[hold]=f
        rows.append(dict(fold=f,held_groups=ids[ix].tolist(),held_counts=np.bincount(y[hold],minlength=K).tolist(),
                         fit_counts=np.bincount(y[~hold],minlength=K).tolist()))
    if np.any(fold<0):raise ValueError("Unassigned fold examples")
    return fold,rows


def subset(d,ix):
    return {k:v[ix] for k,v in d.items()}


def variant_context(c,variant):
    if variant=="template":
        c=c.copy();c[:,:8]=0
    elif variant=="local":
        c=np.zeros_like(c)
    elif variant not in VARIANTS:raise ValueError("Unknown variant")
    return c


def infer(torch,model,d,active,cfg,device,variant):
    from ecg_core.models.beat import active_logits
    model.eval();mask=torch.as_tensor(active,dtype=torch.bool,device=device);out=[]
    with torch.inference_mode():
        for i in range(0,len(d["x"]),cfg["batch_size"]):
            j=slice(i,i+cfg["batch_size"])
            x=torch.from_numpy(d["x"][j,None,:]).to(device)
            rr=torch.from_numpy(d["rr"][j]).to(device)
            cx=torch.from_numpy(variant_context(d["context"][j],variant)).to(device)
            p=torch.softmax(active_logits(model(x,rr,cx),mask),1)
            if not torch.isfinite(p).all():raise ValueError("Nonfinite context inference")
            out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.empty((0,K),np.float32)


def mining_pool(y,p,top):
    """Hard S/V negatives identified exclusively in the current fitting set."""
    pools=[];summary={}
    for c in (1,2):
        ix=np.flatnonzero(y!=c)
        take=ix[np.argsort(-p[ix,c],kind="stable")[:top]]
        pools.append(take)
        summary[BEAT_CLASSES[c]]=dict(count=len(take),true_class_counts=np.bincount(y[take],minlength=K).tolist())
    return np.unique(np.concatenate(pools)),summary


def train_indices(y,w,rng,draws,hard=None,fraction=0):
    p=w[y].astype(float);p=.5/len(y)+.5*p/p.sum()
    n=min(draws,len(y));h=int(n*fraction) if hard is not None and len(hard) else 0
    ix=rng.choice(len(y),size=n-h,replace=True,p=p)
    if h:ix=np.concatenate((ix,rng.choice(hard,h,replace=True)))
    rng.shuffle(ix)
    return ix,h


def fit(torch,d,cfg,variant,epochs,seed,device,out,tag,identity):
    from ecg_core.models.beat_context import ContextBeatNet
    from ecg_core.models.beat import active_logits
    torch.manual_seed(seed)
    if device.type=="cuda":torch.cuda.manual_seed_all(seed)
    model=ContextBeatNet(cfg["channels"],variant!="local").to(device)
    counts,active,w=weights_for(d["y"],cfg["max_class_weight"])
    mask=torch.as_tensor(active,dtype=torch.bool,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    hard=None;history=[]
    for ep in range(1,epochs+1):
        mining=None
        if variant=="context_hard" and ep>1 and (ep-2)%cfg["hard_mining_every"]==0:
            p=infer(torch,model,d,active,cfg,device,variant)
            hard,mining=mining_pool(d["y"],p,cfg["hard_top_per_class"])
        rng=np.random.default_rng(seed+ep)
        order,nhard=train_indices(d["y"],w,rng,cfg["draws_per_epoch"],hard,cfg["hard_fraction"])
        model.train();total=0.
        for j in range(0,len(order),cfg["batch_size"]):
            ix=order[j:j+cfg["batch_size"]];x=torch.from_numpy(d["x"][ix,None,:]).to(device)
            rr=torch.from_numpy(d["rr"][ix]).to(device)
            cx=torch.from_numpy(variant_context(d["context"][ix],variant)).to(device)
            target=torch.from_numpy(d["y"][ix]).to(device)
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(active_logits(model(x,rr,cx),mask),target)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite context training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();total+=float(loss.detach().cpu())*len(ix)
        history.append(dict(epoch=ep,loss=total/len(order),draws=len(order),hard_draws=nhard,hard_mining=mining))
        # Fixed epoch budget; do not choose the fold epoch from held fold outcomes.
        atomic_torch_save(torch,dict(state_dict=ckpt_model(model),optimizer=opt.state_dict(),
            variant=variant,tag=tag,epoch=ep,seed=seed,active=active.tolist(),identity=identity,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
            history=history,hard_pool=hard.tolist() if hard is not None else [],
            fit_examples=len(d["y"])),out/f"{tag}_last.pt")
        write_json(out/f"{tag}_history.json",dict(variant=variant,train_counts=counts.tolist(),epochs=history))
        print("M6",tag,"epoch",ep,"/",epochs,"loss",round(total/len(order),5),"hard draws",nhard,flush=True)
    return model,active


def report(y,p,active,groups):
    pred=p.argmax(1)
    return dict(overall=classification_metrics(y,pred,active),
        by_patient={str(g):classification_metrics(y[groups==g],pred[groups==g],active) for g in sorted(set(groups))})


def crossfit(torch,d,fold,cfg,variant,device,out,identity):
    p=np.full((len(d["y"]),K),np.nan,np.float32);rows=[];files=[]
    for f in range(cfg["folds"]):
        held=fold==f;train=subset(d,~held);val=subset(d,held)
        if set(train["patient_group"])&set(val["patient_group"]):raise ValueError("Inner group leakage")
        tag=f"{variant}_fold{f+1}"
        model,active=fit(torch,train,cfg,variant,cfg["fold_epochs"],cfg["seed"]+100*f,device,out,tag,identity)
        q=infer(torch,model,val,active,cfg,device,variant);p[held]=q
        rows.append(dict(fold=f,fit_groups=sorted(set(train["patient_group"])),
            held_groups=sorted(set(val["patient_group"])),active=active.tolist(),
            metrics=report(val["y"],q,active,val["patient_group"])))
        files.extend([f"{tag}_last.pt",f"{tag}_history.json"])
    if not np.isfinite(p).all():raise ValueError("Incomplete OOF predictions")
    active=np.bincount(d["y"],minlength=K)>0
    result=dict(variant=variant,folds=rows,pooled=report(d["y"],p,active,d["patient_group"]))
    result["selection_score"]=selection_score(result["pooled"]["overall"])
    f=f"{variant}_oof.npz";save_npz(out/f,probabilities=p,reference_class=d["y"],fold=fold,
        record_id=d["record_id"],patient_group=d["patient_group"],source_sample=d["source_sample"])
    j=f"{variant}_oof.json";write_json(out/j,result)
    print("M6 OOF",variant,result["selection_score"],flush=True)
    return p,result,files+[f,j]


def patient_bootstrap(ablation,seed,replicates=1000):
    """Paired patient-cluster OOF bootstrap; descriptive, not a corrected CI."""
    groups=sorted(ablation["local"]["pooled"]["by_patient"])
    if not groups or replicates<1:raise ValueError("Empty patient bootstrap")
    matrices={}
    for v,result in ablation.items():
        if set(result["pooled"]["by_patient"])!=set(groups):raise ValueError("Patient comparison mismatch")
        matrices[v]=np.asarray([result["pooled"]["by_patient"][g]["confusion_matrix"] for g in groups],dtype=np.int64)
    rng=np.random.default_rng(seed);draw=rng.integers(0,len(groups),size=(replicates,len(groups)))
    values={}
    for v,cm in matrices.items():
        z=cm[draw].sum(1);diag=np.diagonal(z,axis1=1,axis2=2)
        support=z.sum(2);den=support+z.sum(1)
        score=np.divide(2*diag,den,out=np.zeros_like(den,dtype=float),where=den>0)[:,:3]
        score[np.any(support[:,:3]==0,axis=1)]=np.nan
        values[v]=np.column_stack((score,score.mean(1)))
    comparisons={}
    for v,score in values.items():
        delta=score-values["local"];mask=np.isfinite(delta).all(1)
        comparisons[v]=dict(valid_replicates=int(mask.sum()),delta_vs_local={
            k:dict(mean=float(np.mean(delta[mask,i])),p025=float(np.quantile(delta[mask,i],.025)),
                   p975=float(np.quantile(delta[mask,i],.975))) if mask.any() else None
            for i,k in enumerate(("N","S","V","NSV_macro"))})
    return dict(method="paired_original_train_patient_resampling_descriptive",replicates=replicates,
                groups=len(groups),selection_adjusted=False,comparisons=comparisons)


def calibrated(p,temp):
    """Temperature on nonzero probabilities, preserving inactive class zeros."""
    p=np.asarray(p,float)
    if p.ndim!=2 or p.shape[1]!=K or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError("Invalid probability array")
    q=p**(1./temp)
    return q/q.sum(1,keepdims=True)


def gate_metrics(y,p,c,t):
    pred=p.argmax(1);accepted=(pred==c)&(p[:,c]>=t) if t is not None else np.zeros(len(y),bool)
    tp=int(np.sum(accepted&(y==c)));fp=int(np.sum(accepted&(y!=c)));support=int(np.sum(y==c))
    return dict(threshold=t,tp=tp,fp=fp,fn=support-tp,reference=support,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/support if support else None,
        accepted=tp+fp,referred=int(np.sum(pred==c))-tp-fp)


def select_gate(y,p,cfg):
    """Exploratory cross-fitted review operating point; not a safety certificate."""
    trials=[]
    for t in cfg["temperature_grid"]:
        q=calibrated(p,t);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-12)).mean())
        trials.append(dict(temperature=t,nll=loss))
    best=min(trials,key=lambda x:x["nll"]);q=calibrated(p,best["temperature"])
    gates={};details={}
    for c in (1,2):
        tests=[gate_metrics(y,q,c,t) for t in cfg["gate_grid"]]
        feasible=[r for r in tests if r["precision"] is not None and r["recall"] is not None
            and r["precision"]>=cfg["gate_min_precision"] and r["recall"]>=cfg["gate_min_recall"]]
        winner=max(feasible,key=lambda r:(r["recall"],r["precision"],r["threshold"])) if feasible else gate_metrics(y,q,c,None)
        gates[BEAT_CLASSES[c]]=winner["threshold"]
        details[BEAT_CLASSES[c]]=dict(trials=tests,selected=winner)
    return dict(temperature=best["temperature"],temperature_trials=trials,gates=gates,details=details,
                selection_scope="original_train_group_oof_only",auto_confirm_allowed=False)


def reject_mask(p,policy):
    q=calibrated(p,policy["temperature"]);pred=q.argmax(1);rejected=np.zeros(len(q),bool)
    for c in (1,2):
        t=policy["gates"][BEAT_CLASSES[c]]
        rejected|=(pred==c)&((q[:,c]<t) if t is not None else np.ones(len(q),bool))
    return q,rejected


def diagnostic(y,p,groups,active,policy):
    r=report(y,p,active,groups);q,rejected=reject_mask(p,policy);pred=p.argmax(1)
    r["review_policy"]={BEAT_CLASSES[c]:gate_metrics(y,q,c,policy["gates"][BEAT_CLASSES[c]]) for c in (1,2)}
    r["referred_count"]=int(rejected.sum())
    r["error_sources"]={BEAT_CLASSES[c]:dict(false_positive_true_classes=np.bincount(y[(pred==c)&(y!=c)],minlength=K).tolist(),
        false_negative_predicted_classes=np.bincount(pred[(y==c)&(pred!=c)],minlength=K).tolist()) for c in (1,2)}
    return r


def aligned_previous(folder,method,split,d):
    with np.load(folder/f"{method}_{split}_predictions.npz",allow_pickle=False) as z:
        if any(not np.array_equal(z[k],d[dst]) for k,dst in
            (("reference_class","y"),("source_sample","source_sample"),("record_id","record_id"),("patient_group","patient_group"))):
            raise ValueError("Previous prediction coordinate mapping mismatch")
        return z["probabilities"].copy()


def classify_context(work,centers,length,fs,h4_cfg,predict,record_id,policy):
    pos=native_points(centers,length);x,rr,ix=crop_features(work,pos,length,fs,h4_cfg)
    sel=pos[np.asarray(ix,dtype=int)]
    d=dict(x=x,rr=rr,context=context_features(x,rr,sel,np.full(len(sel),record_id),fs))
    p=predict(d);q,reject=reject_mask(p,policy)
    base=[dict(source_sample=int(a),class_label=None,class_probabilities=None,reason="incomplete_crop",
               requires_review=True,auto_confirm_allowed=False) for a in pos]
    reviewed=[dict(v) for v in base]
    for i,raw,cal,rej in zip(ix,p,q,reject,strict=True):
        c=BEAT_CLASSES[int(raw.argmax())]
        base[i].update(class_label=c,class_probabilities=raw.tolist(),reason=None)
        reviewed[i].update(class_label=None if rej else c,class_probabilities=None if rej else cal.tolist(),
                           reason="review_referred" if rej else None,
                           original_class=c,original_class_probabilities=raw.tolist())
    return base,reviewed


def external(torch,model,active,variant,cfg,h3_cfg,h4_cfg,cascade_cfg,h3,h3idx,prior,previous,policy,device,out):
    """Same fixed centers/wave hashes as M5; no test-driven policy selection."""
    import wfdb
    ext=h3_cfg["external"];entries=h3idx["records"];rows=read(prior/"external_records.json")["records"]
    if [x["record_id"] for x in entries]!=[z["record_id"] for z in rows]:raise ValueError("External inventory mismatch")
    report_rows={m:[] for m in ("raw","review_gated")};files=[]
    for e,old in zip(entries,rows,strict=True):
        rid=e["record_id"];print("M6 EXTERNAL",rid,len(report_rows["raw"])+1,"/",len(entries),flush=True)
        if e["artifact"]!=f"incart_record_{rid}.json" or old["artifact"]!=f"upgrade_record_{rid}.json":raise ValueError("Artifact name mismatch")
        if hash_file(h3/e["artifact"])!=e["sha256"] or hash_file(prior/old["artifact"])!=old["sha256"]:raise ValueError("Frozen artifact checksum mismatch")
        a=read(h3/e["artifact"]);b=read(prior/old["artifact"]);length=a["source_samples"];fs=a["source_fs_hz"]
        if (a["record_id"]!=rid or b["record_id"]!=rid or fs!=257 or a["source_lead"].strip().upper()!="II"
                or b["signal_sha256"]!=a["signal_sha256"]):raise ValueError("Frozen waveform identity mismatch")
        header=retry(lambda:wfdb.rdheader(rid,pn_dir=ext["pn_dir"]))
        leads=[i for i,n in enumerate(header.sig_name) if n.strip().upper()=="II"]
        if len(leads)!=1:raise ValueError("Source fixed lead unavailable")
        rec=retry(lambda:wfdb.rdrecord(rid,pn_dir=ext["pn_dir"],channels=leads,physical=True))
        if rec.fs!=fs or rec.p_signal.shape!=(length,1):raise ValueError("External source extent changed")
        x=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
        if not np.isfinite(x).all() or hashlib.sha256(x.tobytes()).hexdigest()!=a["signal_sha256"]:raise ValueError("External waveform checksum mismatch")
        ref={r["sample"]:MITDB_MAP[r["symbol"]] for r in a["raw_annotations"] if 0<=r["sample"]<length and r["symbol"] in MITDB_MAP}
        if sorted(ref)!=a["reference_centers"]:raise ValueError("External reference mapping changed")
        work=resample_poly(x,250,fs).astype(np.float32)
        detail={m:{} for m in report_rows};summ={m:{} for m in report_rows}
        for name,centers in (("h3_guarded",a["primary_centers"]["guarded"]),("oracle",sorted(ref))):
            if centers!=[v["source_sample"] for v in b["methods"][name]["beats"]]:raise ValueError("Frozen candidate center stream changed")
            raw,gated=classify_context(work,centers,length,fs,h4_cfg,
                lambda d:infer(torch,model,d,active,cfg,device,variant),rid,policy)
            for mode,beats in (("raw",raw),("review_gated",gated)):
                score,mapping=score_cascade(ref,beats,fs,cascade_cfg["location_tolerance_ms"],active)
                if score["location"]!=b["methods"][name]["scores"]["location"]:raise ValueError("Frozen location score changed")
                stats=coarse_stats(ref,beats,fs)
                detail[mode][name]=dict(beats=beats,scores=score,statistics=stats,reference_centered=name=="oracle")
                summ[mode][name]=dict(scores=score,statistics=stats)
                if name=="h3_guarded":
                    pat=record_patterns(ref,beats,mapping,length,cascade_cfg)
                    detail[mode][name]["patterns"]=pat
                    summ[mode][name]["pattern_counts"]={k:v["counts"] for k,v in pat.items()}
        f=f"context_record_{rid}.json"
        write_json(out/f,dict(record_id=rid,source_samples=length,source_fs_hz=fs,lead="II",
            signal_sha256=a["signal_sha256"],methods=detail,auto_confirm_allowed=False))
        files.append(f)
        for mode in report_rows:
            report_rows[mode].append(dict(record_id=rid,artifact=f,sha256=hash_file(out/f),methods=summ[mode]))
        write_json(out/"external_records.json",dict(modes=report_rows,expected=len(entries),processed=len(report_rows["raw"])))
    error_review={}
    for mode,rr in report_rows.items():
        cm=np.sum([z["methods"]["h3_guarded"]["scores"]["matched_class_confusion"] for z in rr],axis=0)
        error_review[mode]=dict(matched_confusion=cm.tolist(),
            worst_s_count_error=sorted([dict(record_id=z["record_id"],
                reference=z["methods"]["h3_guarded"]["statistics"]["by_class"]["S"]["reference"],
                observed=z["methods"]["h3_guarded"]["statistics"]["by_class"]["S"]["observed"],
                absolute_error=abs(z["methods"]["h3_guarded"]["statistics"]["by_class"]["S"]["count_difference"])) for z in rr],
                key=lambda z:-z["absolute_error"])[:5])
    result=dict(previous=previous["external"],error_review=error_review,modes={m:{name:pooled(rr,active,name) for name in ("h3_guarded","oracle")}
        for m,rr in report_rows.items()},records=len(entries),clinical_pattern_reference=False,
        previously_exposed_only=True,auto_confirm_allowed=False)
    write_json(out/"external_comparison.json",result)
    return result,files+["external_records.json","external_comparison.json"]


def stress_data(d,kind,seed):
    x=d["x"].copy()
    if kind=="amplitude_065":x*=.65
    elif kind=="noise_003mv":x+=np.random.default_rng(seed).normal(0,.03,x.shape).astype(np.float32)
    elif kind=="polarity_inverted":x*=-1
    else:raise ValueError("Unknown stress condition")
    return dict(d,x=x,context=context_features(x,d["rr"],d["source_sample"],d["record_id"],360,d["crop_valid_fraction"]>=1))


def compact_scores(m):
    z=m["overall"] if "overall" in m else m
    return dict(micro_f1=z["micro_f1"],macro_reference_present=z["macro_f1_reference_present"],
        classes={c:{k:v[k] for k in ("support","tp","fp","fn","precision","recall","f1")} for c,v in z["per_class"].items()})


def review_digest(fold_report,ablation,bootstrap,selection,internal,stress,external_result):
    measures={}
    for label,value in (("legacy",external_result["previous"]["legacy"]["h3_guarded"]),
                        ("m5",external_result["previous"]["selected"]["h3_guarded"]),
                        ("m6_raw",external_result["modes"]["raw"]["h3_guarded"]),
                        ("m6_review_gated",external_result["modes"]["review_gated"]["h3_guarded"])):
        measures[label]=dict(location_f1=value["location"]["f1"],classification=compact_scores(value["classification"]),
            pattern_proxy={k:z["micro"] for k,z in value["pattern_proxy"].items()},count_errors=value["count_errors"],
            unavailable=value["unavailable"])
    return dict(schema_version="0.1.0",research_only=True,automatic_promotion=False,
        validation_strategy="three patient-group folds inside original training split; no exposed test tuning",
        fold_support=[dict(fold=v["fold"],held_counts=v["held_counts"],fit_counts=v["fit_counts"]) for v in fold_report],
        ablations={v:dict(objective=z["selection_score"],scores=compact_scores(z["pooled"]),
            folds=[dict(fold=f["fold"],scores=compact_scores(f["metrics"])) for f in z["folds"]]) for v,z in ablation.items()},
        selected=selection["variant"],paired_oof_bootstrap=bootstrap,review_policy=selection["policy"],
        internal={method:{split:compact_scores(z) for split,z in val.items()} for method,val in internal.items()},
        stress={condition:{method:compact_scores(z) for method,z in val.items()} for condition,val in stress.items()},
        external_detected=measures,external_error_review=external_result["error_review"],
        external_oracle={m:compact_scores(z["oracle"]["classification"]) for m,z in external_result["modes"].items()},
        limitations=["Original train and all retrospective held-out sources were previously used in research",
            "OOF model/temperature/gate selection shares the same cross-fitted sample; optimistic selection possible",
            "Refit model calibration transfer must be validated, and no threshold guarantees clinical safety",
            "Reference-center MITDB experiments are not end-to-end; INCART detected results use frozen H3",
            "Record-derived templates are unsupervised, offline, not normal labels",
            "H8 pattern proxies are not independently annotated clinical events",
            "Synthetic stress does not establish wearable validation; missing quality gating and clinical review"])

def run(cfg,h2_cfg,h4_cfg,h3_cfg,prior_cfg,cascade_cfg,project,out,commit):
    import torch
    from ecg_core.models.beat import H4BeatNet
    validate(cfg)
    exp=Path(project)/"experiments";out=Path(out);out.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1,min(cfg["cpu_threads"],os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True,warn_only=True)
    if device.type=="cuda":
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    identity=dict(config=cfg,git_commit=commit,packages=runtime_versions(),device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        feature_names=list(FEATURE_NAMES),auto_confirm_allowed=False)
    state=dict(status="running",identity=identity,started_utc=utc())
    progress={t:dict(status="pending") for t in TASKS};files=set();task=None
    write_json(out/"run_manifest.json",state)
    def start(t):
        nonlocal task
        task=t;progress[t]=dict(status="running",started_utc=utc())
        write_json(out/"task_progress.json",progress);print("M6 START",t,flush=True)
    def done(t,names):
        files.update(names);progress[t].update(status="complete",completed_utc=utc(),
            artifact_sha256={f:hash_file(out/f) for f in names})
        write_json(out/"task_progress.json",progress);print("M6 DONE",t,flush=True)
    try:
        start(TASKS[0])
        prior,previous,manifest=prior_archive(exp,prior_cfg,h4_cfg)
        h3,hm,h3idx=input_archive(exp,h3_cfg)
        if (previous["identity"]["h3"]["sha256"]!=hash_file(h3/"metrics.json")
            or previous["identity"]["h3"]["run"]!=h3.name
            or cascade_cfg["source_fs_hz"]!=h3_cfg["external"]["native_fs"]
            or cascade_cfg["work_fs_hz"]!=250
            or cascade_cfg["pattern_score_gates"]!=[0.0,0.7]
            or cascade_cfg["location_tolerance_ms"]!=50):
            raise ValueError("Frozen external source configuration mismatch")
        data=verify_cached_data(prior,manifest,h2_cfg)
        identity.update(prior=dict(run=prior.name,metrics_sha256=hash_file(prior/"metrics.json"),
                         dataset_manifest_sha256=hash_file(prior/"dataset_manifest.json")),
                        h3=dict(run=h3.name,metrics_sha256=hash_file(h3/"metrics.json")),
                        h4_input=h4_cfg,cascade_config=cascade_cfg)
        write_json(out/"run_manifest.json",state)
        write_json(out/"source_verification.json",dict(identity=identity,
            splits={s:dict(beats=len(d["y"]),groups=len(set(d["patient_group"])),
                counts=np.bincount(d["y"],minlength=K).tolist(),
                context_available={k:int(np.sum(d["context"][:,i]>0.5)) for k,i in
                    (("previous",3),("next",7),("template",11))}) for s,d in data.items()}))
        done(TASKS[0],["source_verification.json"])
        start(TASKS[1]);train=data["train"]
        fold,fold_report=group_folds(train["y"],train["patient_group"],cfg["seed"],cfg["folds"])
        write_json(out/"fold_manifest.json",dict(folds=fold_report,scope=cfg["selection_scope"],
            excludes_outer_validation_and_test=True))
        save_npz(out/"fold_assignment.npz",fold=fold,source_sample=train["source_sample"],
                 record_id=train["record_id"],patient_group=train["patient_group"])
        identity["fold_manifest_sha256"]=hash_file(out/"fold_manifest.json")
        write_json(out/"run_manifest.json",state);done(TASKS[1],["fold_manifest.json","fold_assignment.npz"])
        predictions={};ablation={}
        for t,v in zip(TASKS[2:6],VARIANTS,strict=True):
            start(t)
            predictions[v],ablation[v],names=crossfit(torch,train,fold,cfg,v,device,out,identity)
            done(t,names)
        start(TASKS[6])
        variant=max(VARIANTS,key=lambda v:ablation[v]["selection_score"])
        policy=select_gate(train["y"],predictions[variant],cfg)
        selection=dict(variant=variant,objective="pooled OOF N/S/V macro-F1",
            scores={v:a["selection_score"] for v,a in ablation.items()},fixed_refit_epochs=cfg["refit_epochs"],
            policy=policy,no_test_selection=True,auto_confirm_allowed=False,automatic_promotion=False)
        write_json(out/"selection.json",selection)
        write_json(out/"oof_ablation.json",ablation)
        bootstrap=patient_bootstrap(ablation,cfg["seed"]+999)
        write_json(out/"oof_patient_bootstrap.json",bootstrap)
        done(TASKS[6],["selection.json","oof_ablation.json","oof_patient_bootstrap.json"])
        start(TASKS[7])
        model,active=fit(torch,train,cfg,variant,cfg["refit_epochs"],cfg["seed"]+1000,device,out,"selected_refit",identity)
        # Freeze a standalone weights-only candidate plus known training state.
        atomic_torch_save(torch,dict(state_dict=ckpt_model(model),variant=variant,active=active.tolist(),
            identity=identity,selection_sha256=hash_file(out/"selection.json")),out/"selected_model.pt")
        done(TASKS[7],["selected_refit_last.pt","selected_refit_history.json","selected_model.pt"])
        start(TASKS[8])
        old_active=np.asarray([c in previous["identity"]["active_train_classes"] for c in BEAT_CLASSES])
        internal={m:{} for m in ("legacy","m5","m6")};names=[]
        for split in ("validation","test"):
            d=data[split]
            for m,method in (("legacy","legacy"),("m5","selected")):
                q=aligned_previous(prior,method,split,d)
                # Legacy and M5 archive are six-class outputs. Derive score availability
                # from corresponding checkpoint identities, not observed labels.
                act=np.asarray([previous["internal"][method][split]["overall"]["per_class"][c]["trained"]
                                for c in BEAT_CLASSES])
                internal[m][split]=report(d["y"],q,act,d["patient_group"])
                if internal[m][split]["overall"]!=previous["internal"][method][split]["overall"]:
                    raise ValueError("Archived internal comparator score changed")
            q=infer(torch,model,d,active,cfg,device,variant)
            internal["m6"][split]=diagnostic(d["y"],q,d["patient_group"],active,policy)
            c,ref=reject_mask(q,policy)
            f=f"m6_{split}_predictions.npz"
            save_npz(out/f,probabilities=q,calibrated_probabilities=c,referred=ref,reference_class=d["y"],
                record_id=d["record_id"],patient_group=d["patient_group"],source_sample=d["source_sample"])
            names.append(f)
        write_json(out/"internal_comparison.json",internal)
        done(TASKS[8],names+["internal_comparison.json"])
        start(TASKS[9])
        win=previous["selection"]["selected"]["variant"]
        ck=torch.load(prior/f"{win}_best.pt",map_location="cpu",weights_only=True)
        if ck["identity"]!=previous["identity"] or ck["variant"]!=win or ck["active_train_classes"]!=previous["identity"]["active_train_classes"]:
            raise ValueError("Frozen previous stress comparator mismatch")
        m5=H4BeatNet(h4_cfg["training"]["channels"],h4_cfg["training"]["embedding_dim"]).to(device)
        m5.load_state_dict(ck["state_dict"])
        mask=torch.as_tensor(old_active,dtype=torch.bool,device=device)
        stress={}
        for i,kind in enumerate(cfg["stress"]):
            print("M6 STRESS",kind,flush=True)
            d=stress_data(data["test"],kind,cfg["seed"]+i)
            q,_=infer_legacy(torch,m5,d["x"],d["rr"],mask,cfg["batch_size"],device)
            z=infer(torch,model,d,active,cfg,device,variant)
            stress[kind]=dict(m5=report(d["y"],q,old_active,d["patient_group"]),
                m6=diagnostic(d["y"],z,d["patient_group"],active,policy))
            write_json(out/"stress_comparison.json",stress)
        done(TASKS[9],["stress_comparison.json"])
        start(TASKS[10])
        ext,names=external(torch,model,active,variant,cfg,h3_cfg,h4_cfg,cascade_cfg,h3,h3idx,prior,previous,policy,device,out)
        done(TASKS[10],names)
        start(TASKS[11])
        digest=review_digest(fold_report,ablation,bootstrap,selection,internal,stress,ext)
        write_json(out/"review_digest.json",digest);done(TASKS[11],["review_digest.json"])
        files.add("task_progress.json")
        metrics=dict(status="complete",identity=identity,task_status=progress,selection=selection,
            digest=digest,artifact_sha256={f:hash_file(out/f) for f in sorted(files)})
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),
            metrics_sha256=hash_file(out/"metrics.json"));write_json(out/"run_manifest.json",state)
        print("M6_CONTEXT_BATCH_READY_FOR_REVIEW",out,flush=True);return metrics
    except Exception as e:
        if task:progress[task].update(status="failed",error=f"{type(e).__name__}: {e}")
        write_json(out/"task_progress.json",progress);state.update(status="failed",failed_task=task,error=str(e))
        write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","h2-config","h4-config","h3-config","prior-config","cascade-config","project","run-dir"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.h2_config),read(a.h4_config),read(a.h3_config),read(a.prior_config),
        read(a.cascade_config),a.project,a.run_dir,commit)


if __name__=="__main__":main()
