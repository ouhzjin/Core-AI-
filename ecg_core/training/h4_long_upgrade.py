"""Full-length MITDB H4 retraining, validation-only selection, frozen INCART regression.

Research only. No test-derived choice, clinical diagnoses or automatically promoted model.
"""
import argparse
import copy
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ecg_core.data import mitdb_qrs
from ecg_core.data.beat import extract_record, validate_config as validate_h4
from ecg_core.data.butqdb import hash_file, retry, write_json
from ecg_core.data.contracts import to_mv
from ecg_core.data.labels import BEAT_CLASSES, MITDB_MAP, mitdb_patient_group
from ecg_core.evaluation.beat import classification_metrics, summarize_counts
from ecg_core.evaluation.qrs_guard import pool_scores
from ecg_core.evaluation.patterns import summarize as summarize_patterns
from ecg_core.training.beat import infer
from ecg_core.training.h3_batch import read, utc
from ecg_core.training.long_cascade import (input_archive, load_pinned_model, classify_centers,
    score_cascade, coarse_stats, record_patterns, aggregate)
from ecg_core.training.quality import atomic_torch_save, ckpt_model, runtime_versions
from scripts.workbench import verify_run

VARIANTS = ("weighted_ce", "balanced_augmented")
TASKS = ("01_verify_frozen_sources", "02_full_mitdb_dataset", "03_weighted_ce", "04_balanced_augmented",
         "05_frozen_selection_and_internal_test", "06_external_cascade_regression")
M5_REQUIRED = ("task_progress.json", "source_verification.json", "record_index.json",
               "record_evaluation.json", "cascade_summary.json", "review_index.json")
K = len(BEAT_CLASSES)


def validate(cfg):
    if (cfg["purpose"], cfg["seconds_per_record"], cfg["variants"], cfg["selection_classes"],
        cfg["selection_scope"], cfg["external_scope"]) != (
        "full_length_h4_research_upgrade", 1800, list(VARIANTS), ["N","S","V"],
        "mitdb_validation_only", "previously_exposed_incart_regression_only"):
        raise ValueError("Frozen upgrade scope or selection changed")
    if not (1 <= cfg["epochs_per_variant"] <= 50 and 2 <= cfg["batch_size"] <= 256
            and 1 <= cfg["draws_per_epoch"] <= 100000 and 1 <= cfg["cpu_threads"] <= 16
            and 1 <= cfg["max_class_weight"] <= 16 and 0.9 <= cfg["minimum_record_fraction"] <= 1
            and 0 < cfg["learning_rate"] <= .01 and 0 <= cfg["weight_decay"] <= .1):
        raise ValueError("Invalid training configuration")


def selection_score(metrics):
    """Fixed validation-only objective; absence cannot produce an inflated score."""
    values = [metrics["per_class"][c] for c in ("N", "S", "V")]
    if any(not v["support"] or not v["trained"] or v["f1"] is None for v in values):
        raise ValueError("Validation N/S/V support and train availability are required")
    return float(np.mean([v["f1"] for v in values]))


def weights_for(y, cap):
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=K)
    active = counts > 0
    if not active[:3].all():
        raise ValueError("Train split missing a target N/S/V class")
    w = np.zeros(K, dtype=np.float32)
    w[active] = np.minimum(np.sqrt(counts.max()/counts[active]), cap)
    return counts, active, w


def epoch_indices(y, w, variant, rng, draws):
    if variant == "weighted_ce":
        return rng.permutation(len(y))[:min(draws, len(y))]
    if variant != "balanced_augmented":
        raise ValueError("Unknown variant")
    # Half natural prevalence, half inverse-square-root frequency, capped; no full rare-class balancing.
    p = w[y].astype(float)
    p = .5/len(y) + .5*p/p.sum()
    return rng.choice(len(y), size=min(draws, len(y)), replace=True, p=p)


def augment(x, rr, rng):
    """Mild mV scaling, offset and additive noise. RR feature semantics left intact."""
    x = np.asarray(x, dtype=np.float32).copy()
    x *= rng.uniform(.85, 1.15, (len(x), 1)).astype(np.float32)
    x += rng.uniform(-.03, .03, (len(x), 1)).astype(np.float32)
    x += rng.normal(0, .01, x.shape).astype(np.float32)
    return x, rr


def save_npz(path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def build_dataset(cfg, h2_cfg, h4_cfg, out, reader=None):
    """Same patient split and source masks; expand duration, not patient independence."""
    reader = reader or mitdb_qrs.read_source
    split = mitdb_qrs.validate_config(h2_cfg)
    validate_h4(h4_cfg)
    source_cfg = dict(h2_cfg, seconds_per_record=cfg["seconds_per_record"])
    records = [r for r in mitdb_qrs.RECORDS if r not in h2_cfg["excluded_records"]]
    parts = {s: [] for s in mitdb_qrs.SPLITS}
    ledger = []
    for i, rid in enumerate(records):
        s = split[mitdb_qrs.group(rid)]
        print("H4 FULL RECORD", i+1, "/", len(records), rid, s, flush=True)
        try:
            rec, meta = reader(rid, source_cfg)
            meta = dict(meta, split=s)
            if (meta["record_id"] != rid or meta["patient_group"] != mitdb_patient_group(rid) or meta["source_fs_hz"] != 360
                    or len(rec["raw"]) != 360*cfg["seconds_per_record"]):
                raise ValueError("Unexpected source identity or extent")
            x, rr, y, rows, exc = extract_record(rec, meta, rec["ref"], h4_cfg, rec["labels"])
            if not len(y):
                raise ValueError("No eligible beat crops")
            g = np.asarray([r["patient_group"] for r in rows])
            if set(g) != {meta["patient_group"]}:
                raise ValueError("Patient group mismatch")
            p = np.asarray([r["source_sample"] for r in rows], dtype=np.int64)
            f = np.asarray([r["source_mask_fraction_in_crop"] for r in rows], dtype=np.float32)
            parts[s].append((x, rr, y, p, np.full(len(y), rid), g, f))
            ledger.append(dict(record_id=rid, split=s, status="complete", metadata=meta,
                raw_mv_sha256=hashlib.sha256(np.asarray(rec["raw"],dtype="<f4").tobytes()).hexdigest(),
                eligible_beats=len(y), exclusions=exc, partially_masked_crops=int(np.sum(f<1)),
                counts=np.bincount(y,minlength=K).tolist()))
        except (ValueError, OSError) as e:
            # Explicit exclusions are visible; broad data loss blocks all training.
            ledger.append(dict(record_id=rid,split=s,status="unavailable",reason=f"{type(e).__name__}: {e}"))
            print("H4 RECORD UNAVAILABLE", rid, str(e), flush=True)
        write_json(out/"dataset_manifest.json",dict(status="building",records=ledger,
            class_order=list(BEAT_CLASSES),source_config=source_cfg))
    result = {}
    for s, rows in parts.items():
        required = sum(v["split"] == s for v in ledger)
        if not rows or len(rows)/required < cfg["minimum_record_fraction"]:
            raise ValueError("Insufficient record coverage in "+s)
        x,rr,y,p,r,g,f = (np.concatenate(v) for v in zip(*rows))
        result[s] = dict(x=x,rr=rr,y=y,source_sample=p,record_id=r,patient_group=g,crop_valid_fraction=f)
        save_npz(out/f"dataset_{s}.npz", **result[s])
    groups = [set(result[s]["patient_group"]) for s in mitdb_qrs.SPLITS]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Patient leakage")
    manifest = dict(status="complete",records=ledger,class_order=list(BEAT_CLASSES),
        source_config=source_cfg,split_sha256=mitdb_qrs.split_digest(h2_cfg),
        source_scope="first 1800s per record; fixed native channel 0; original 207 exclusion",
        crop_policy="legacy valid-center complete crop; partly masked crops explicitly counted",
        splits={s:dict(beats=len(d["y"]),groups=sorted(set(d["patient_group"])),
            counts=np.bincount(d["y"],minlength=K).tolist(),
            sha256=hash_file(out/f"dataset_{s}.npz")) for s,d in result.items()})
    write_json(out/"dataset_manifest.json",manifest)
    return result, manifest


def evaluate(torch, model, data, active, cfg, device):
    mask = torch.as_tensor(active,dtype=torch.bool,device=device)
    p,_ = infer(torch,model,data["x"],data["rr"],mask,cfg["batch_size"],device)
    pred = p.argmax(axis=1)
    report = dict(overall=classification_metrics(data["y"],pred,active),
                  by_patient={str(g):classification_metrics(data["y"][data["patient_group"]==g],
                      pred[data["patient_group"]==g],active) for g in sorted(set(data["patient_group"]))})
    return p, report


def fit_variant(torch, base, train, val, active, w, cfg, device, variant, out, identity):
    from ecg_core.models.beat import active_logits
    torch.manual_seed(cfg["seed"])
    if device.type=="cuda":torch.cuda.manual_seed_all(cfg["seed"])
    model=copy.deepcopy(base).to(device)
    mask=torch.as_tensor(active,dtype=torch.bool,device=device)
    weight=torch.as_tensor(w,device=device) if variant=="weighted_ce" else None
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    best_score=-1.;best_epoch=None;best=None;history=[]
    for epoch in range(1,cfg["epochs_per_variant"]+1):
        rng=np.random.default_rng(cfg["seed"]+epoch)
        order=epoch_indices(train["y"],w,variant,rng,cfg["draws_per_epoch"])
        model.train();total=0.
        for j in range(0,len(order),cfg["batch_size"]):
            idx=order[j:j+cfg["batch_size"]]
            x,rr=train["x"][idx],train["rr"][idx]
            if variant=="balanced_augmented":x,rr=augment(x,rr,rng)
            x=torch.from_numpy(x[:,None,:]).to(device);rr=torch.from_numpy(rr).to(device)
            y=torch.from_numpy(train["y"][idx]).to(device)
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(active_logits(model(x,rr)["logits"],mask),y,weight=weight)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite H4 loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();total+=float(loss.detach().cpu())*len(idx)
        _,report=evaluate(torch,model,val,active,cfg,device)
        score=selection_score(report["overall"])
        if score>best_score:
            best_score=score;best_epoch=epoch;best=ckpt_model(model)
        history.append(dict(epoch=epoch,train_loss=total/len(order),draws=len(order),
                            validation_score=score,validation=report["overall"]))
        atomic_torch_save(torch,dict(identity=identity,variant=variant,state_dict=ckpt_model(model),
            optimizer=opt.state_dict(),best_model=best,best_epoch=best_epoch,best_score=best_score,
            history=history,completed_epoch=epoch,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else []),out/f"{variant}_last.pt")
        write_json(out/f"{variant}_history.json",dict(epochs=history,best_epoch=best_epoch,best_score=best_score))
        print("H4",variant,"epoch",epoch,"/",cfg["epochs_per_variant"],
              "validation N/S/V macro-F1",round(score,5),flush=True)
    model.load_state_dict(best)
    atomic_torch_save(torch,dict(identity=identity,variant=variant,state_dict=best,best_epoch=best_epoch,
        best_score=best_score,active_train_classes=[c for c,a in zip(BEAT_CLASSES,active) if a]),out/f"{variant}_best.pt")
    return model, dict(variant=variant,best_epoch=best_epoch,validation_score=best_score)


def frozen_m5(exp, cascade_cfg):
    runs=sorted(p for p in exp.glob("m5_long_cascade_*") if p.is_dir())
    if len(runs)!=1:raise ValueError("Exactly one completed M5 cascade required")
    p=runs[0];status,note=verify_run(p,M5_REQUIRED)
    if status!="verified":raise ValueError("M5 cascade integrity: "+note)
    m=read(p/"metrics.json");idx=read(p/"record_index.json");rows=read(p/"record_evaluation.json")
    active=np.asarray([c in m["identity"]["active_classes"] for c in BEAT_CLASSES])
    if (m["identity"]["config"]!=cascade_cfg or rows["processed"]!=rows["expected"] or
            len(rows["records"])!=len(idx["records"]) or
            [v["record_id"] for v in idx["records"]]!=idx["expected_records"] or
            [v["record_id"] for v in rows["records"]]!=idx["expected_records"] or
            aggregate(rows["records"],active)!=m["methods"]):
        raise ValueError("M5 scope or aggregate mismatch")
    return p,m,idx


def pooled(rows, active, name):
    r=[x["methods"][name] for x in rows];scores=[x["scores"] for x in r]
    result=dict(location=pool_scores([x["location"] for x in scores]),
        classification=summarize_counts(*(np.sum([v[k] for v in scores],axis=0) for k in ("tp","fp","fn")),active),
        unavailable=sum(v["unclassified"] for v in scores),
        count_errors={c:dict(reference=sum(x["statistics"]["by_class"][c]["reference"] for x in r),
            observed=sum(x["statistics"]["by_class"][c]["observed"] for x in r),
            mean_absolute_record_error=float(np.mean([abs(x["statistics"]["by_class"][c]["count_difference"]) for x in r])))
            for c in BEAT_CLASSES})
    if name=="h3_guarded":
        result["pattern_proxy"]={t:summarize_patterns([x["pattern_counts"][t] for x in r]) for t in r[0]["pattern_counts"]}
    return result


def external_regression(torch, model, active, cfg, h3_cfg, h4_cfg, cascade_cfg,
                        h3, h3index, m5, m5index, old, device, out):
    import wfdb
    ext=h3_cfg["external"];entries=h3index["records"];old_entries=m5index["records"]
    if [x["record_id"] for x in entries]!=[x["record_id"] for x in old_entries]:
        raise ValueError("External record inventories differ")
    mask=torch.as_tensor(active,dtype=torch.bool,device=device)
    def predict(x,rr):return infer(torch,model,x,rr,mask,cfg["batch_size"],device)[0]
    rows=[];files=[]
    for entry,prev in zip(entries,old_entries,strict=True):
        rid=entry["record_id"];print("H4 EXTERNAL",rid,len(rows)+1,"/",len(entries),flush=True)
        if entry["artifact"]!=f"incart_record_{rid}.json" or prev["artifact"]!=f"cascade_record_{rid}.json":
            raise ValueError("Unexpected record artifact name")
        if hash_file(h3/entry["artifact"])!=entry["sha256"] or hash_file(m5/prev["artifact"])!=prev["sha256"]:
            raise ValueError("Frozen record hash mismatch")
        a=read(h3/entry["artifact"]);b=read(m5/prev["artifact"]);length=a["source_samples"];fs=a["source_fs_hz"]
        if (a["record_id"]!=rid or b["record_id"]!=rid or fs!=257 or a["source_lead"].strip().upper()!="II"
            or b["h3_artifact_sha256"]!=entry["sha256"] or b["signal_sha256"]!=a["signal_sha256"]):
            raise ValueError("External record identity mismatch")
        head=retry(lambda:wfdb.rdheader(rid,pn_dir=ext["pn_dir"]))
        li=[i for i,n in enumerate(head.sig_name) if n.strip().upper()=="II"]
        if len(li)!=1:raise ValueError("Missing fixed lead")
        rec=retry(lambda:wfdb.rdrecord(rid,pn_dir=ext["pn_dir"],channels=li,physical=True))
        if rec.fs!=fs or rec.p_signal.shape!=(length,1):raise ValueError("Waveform extent changed")
        x=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
        if not np.isfinite(x).all() or hashlib.sha256(x.tobytes()).hexdigest()!=a["signal_sha256"]:
            raise ValueError("Waveform not identical to M5")
        ref={r["sample"]:MITDB_MAP[r["symbol"]] for r in a["raw_annotations"]
             if 0<=r["sample"]<length and r["symbol"] in MITDB_MAP}
        if sorted(ref)!=a["reference_centers"]:raise ValueError("Reference mapping mismatch")
        work=resample_poly(x,250,fs).astype(np.float32)
        detail={};summary={}
        for name,centers in (("h3_guarded",a["primary_centers"]["guarded"]),("oracle",sorted(ref))):
            if centers!=[v["source_sample"] for v in b["methods"][name]["beats"]]:
                raise ValueError("Frozen M5 center stream changed")
            beats=classify_centers(work,centers,length,fs,h4_cfg,predict)
            score,mapping=score_cascade(ref,beats,fs,cascade_cfg["location_tolerance_ms"],active)
            if score["location"]!=b["methods"][name]["scores"]["location"]:
                raise ValueError("Fixed localization comparison changed")
            stats=coarse_stats(ref,beats,fs)
            detail[name]=dict(beats=beats,scores=score,statistics=stats,reference_centered=name=="oracle")
            summary[name]=dict(scores=score,statistics=stats)
            if name=="h3_guarded":
                p=record_patterns(ref,beats,mapping,length,cascade_cfg)
                detail[name]["patterns"]=p
                summary[name]["pattern_counts"]={t:v["counts"] for t,v in p.items()}
        f=f"upgrade_record_{rid}.json"
        write_json(out/f,dict(record_id=rid,source_fs_hz=fs,source_samples=length,lead="II",
            signal_sha256=a["signal_sha256"],methods=detail,auto_confirm_allowed=False))
        files.append(f);rows.append(dict(record_id=rid,artifact=f,sha256=hash_file(out/f),methods=summary))
        write_json(out/"external_records.json",dict(records=rows,expected=len(entries),processed=len(rows)))
    new={n:pooled(rows,active,n) for n in ("h3_guarded","oracle")}
    legacy_active=np.asarray([c in old["identity"]["active_classes"] for c in BEAT_CLASSES])
    legacy_rows=read(m5/"record_evaluation.json")["records"]
    report=dict(legacy={n:pooled(legacy_rows,legacy_active,n) for n in new},selected=new,
        records=len(rows),scope="previously exposed external regression, no independent validation",
        auto_confirm_allowed=False,clinical_pattern_reference=False)
    write_json(out/"external_comparison.json",report)
    return report,files+["external_comparison.json","external_records.json"]


def run(cfg,h2_cfg,h4_cfg,h3_cfg,cascade_cfg,pins,project,out,commit):
    import torch
    validate(cfg);validate_h4(h4_cfg);mitdb_qrs.validate_config(h2_cfg)
    out=Path(out);exp=Path(project)/"experiments";out.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1,min(cfg["cpu_threads"],os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True,warn_only=True)
    if device.type=="cuda":
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    ident=dict(config=cfg,git_commit=commit,packages=runtime_versions(),device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,auto_confirm_allowed=False)
    state=dict(status="running",identity=ident,started_utc=utc());write_json(out/"run_manifest.json",state)
    progress={t:dict(status="pending") for t in TASKS};files=set();task=None
    def start(t):
        nonlocal task
        task=t;progress[t]=dict(status="running",started_utc=utc())
        write_json(out/"task_progress.json",progress);print("H4 UPGRADE START",t,flush=True)
    def done(t,names):
        files.update(names);progress[t].update(status="complete",completed_utc=utc(),
                 artifact_sha256={f:hash_file(out/f) for f in names})
        write_json(out/"task_progress.json",progress);print("H4 UPGRADE DONE",t,flush=True)
    try:
        start(TASKS[0])
        h3,hm,h3idx=input_archive(exp,h3_cfg);m5,old,m5idx=frozen_m5(exp,cascade_cfg)
        base,legacy,legacy_id=load_pinned_model(torch,exp,pins["runs"]["h4"],h4_cfg,"h4")
        if old["identity"]["h4"]!=legacy_id or old["identity"]["h3"]["metrics_sha256"]!=hash_file(h3/"metrics.json"):
            raise ValueError("M5 legacy H3/H4 identity mismatch")
        old_active=np.asarray([c in legacy["active_train_classes"] for c in BEAT_CLASSES])
        ident.update(legacy_h4=legacy_id,h3=dict(run=h3.name,sha256=hash_file(h3/"metrics.json")),
                     m5=dict(run=m5.name,sha256=hash_file(m5/"metrics.json")),h4_input=h4_cfg)
        write_json(out/"source_verification.json",ident);done(TASKS[0],["source_verification.json"])
        start(TASKS[1]);parts,manifest=build_dataset(cfg,h2_cfg,h4_cfg,out)
        counts,active,w=weights_for(parts["train"]["y"],cfg["max_class_weight"])
        ident.update(dataset_manifest_sha256=hash_file(out/"dataset_manifest.json"),
            train_counts=counts.tolist(),active_train_classes=[c for c,a in zip(BEAT_CLASSES,active) if a],
            train_class_weights=w.tolist())
        write_json(out/"run_manifest.json",state)
        done(TASKS[1],["dataset_manifest.json"]+[f"dataset_{s}.npz" for s in mitdb_qrs.SPLITS])
        base.to(device);_,baseline_val=evaluate(torch,base,parts["validation"],old_active,cfg,device)
        models={};trials=[]
        for t,v in zip(TASKS[2:4],VARIANTS,strict=True):
            start(t)
            models[v],row=fit_variant(torch,base,parts["train"],parts["validation"],active,w,cfg,device,v,out,ident)
            trials.append(row);done(t,[f"{v}_{suffix}" for suffix in ("history.json","last.pt","best.pt")])
        start(TASKS[4])
        # Tie breaks by predeclared variant order and earliest epoch. Only validation determines choice.
        winner=max(trials,key=lambda v:v["validation_score"])
        selection=dict(objective="validation reference-centered N/S/V macro-F1",
            baseline_score=selection_score(baseline_val["overall"]),trials=trials,selected=winner,
            selected_checkpoint_sha256=hash_file(out/f"{winner['variant']}_best.pt"),no_test_selection=True,
            automatic_promotion=False)
        write_json(out/"selection.json",selection)
        chosen=models[winner["variant"]]
        report={};names=["selection.json"]
        for v,model,act in (("legacy",base,old_active),("selected",chosen,active)):
            report[v]={}
            for s in ("validation","test"):
                p,r=evaluate(torch,model,parts[s],act,cfg,device);report[v][s]=r
                f=f"{v}_{s}_predictions.npz"
                save_npz(out/f,probabilities=p,reference_class=parts[s]["y"],source_sample=parts[s]["source_sample"],
                         record_id=parts[s]["record_id"],patient_group=parts[s]["patient_group"]);names.append(f)
        write_json(out/"internal_comparison.json",report);done(TASKS[4],names+["internal_comparison.json"])
        start(TASKS[5]);external,extra=external_regression(torch,chosen,active,cfg,h3_cfg,h4_cfg,cascade_cfg,
            h3,h3idx,m5,m5idx,old,device,out)
        done(TASKS[5],extra);files.add("task_progress.json")
        metrics=dict(status="complete",identity=ident,task_status=progress,selection=selection,
            internal=report,external=external,limitations=["Previously exposed MITDB subjects and INCART records",
            "Reference-centered internal test is not end-to-end","Only selected candidate evaluated externally",
            "Offline bidirectional RR and uncalibrated probabilities","H8 coarse pattern proxies only; no clinical use"],
            artifact_sha256={f:hash_file(out/f) for f in sorted(files)})
        write_json(out/"metrics.json",metrics);state.update(status="complete",completed_utc=utc(),
            metrics_sha256=hash_file(out/"metrics.json"));write_json(out/"run_manifest.json",state)
        print("H4_LONG_UPGRADE_READY_FOR_REVIEW",out,flush=True);return metrics
    except Exception as e:
        if task:progress[task].update(status="failed",error=f"{type(e).__name__}: {e}")
        write_json(out/"task_progress.json",progress);state.update(status="failed",failed_task=task,error=str(e))
        write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","h2-config","h4-config","h3-config","cascade-config","pins","project","run-dir"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args();commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.h2_config),read(a.h4_config),read(a.h3_config),read(a.cascade_config),
        read(a.pins),a.project,a.run_dir,commit)


if __name__=="__main__":main()
