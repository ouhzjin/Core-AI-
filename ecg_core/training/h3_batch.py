"""One workbench run: H3 data/anchor audit, two trainings, selection, stress, external QTDB."""
import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.data.ludb_training import load_source, prepare_arrays
from ecg_core.evaluation.delineation_v2 import (cycle_targets, input_channels, decode_record,
                                               evaluate_rows, rank_report, choose_trial)
from ecg_core.evaluation.interval_pilot import load_frozen
from ecg_core.evaluation.qrs import detect_xqrs
from ecg_core.evaluation.qtdb_external import run_external

TASKS=("01_source_and_observed_anchors","02_cycle_wave_model","03_cycle_anchor_model",
       "04_validation_selection","05_internal_and_noise_stress","06_external_qtdb")


def utc():return datetime.now(timezone.utc).isoformat()


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_measure(p,cfg):
    p=Path(p)
    if p.name!=cfg["measure_run_id"] or hash_file(p/"metrics.json")!=cfg["measure_metrics_sha256"]:
        raise ValueError("Unexpected H3_MEASURE source")
    m,manifest=read(p/"metrics.json"),read(p/"run_manifest.json")
    if (m["status"]!="complete" or manifest["status"]!="complete" or m["identity"]!=manifest["identity"]
            or m["identity"]["git_commit"]!=cfg["measure_commit"]
            or manifest["metrics_sha256"]!=cfg["measure_metrics_sha256"]
            or set(m["artifact_sha256"])!={"interval_candidates.json","evaluation.json"}):
        raise ValueError("H3_MEASURE identity mismatch")
    for f,h in m["artifact_sha256"].items():
        if hash_file(p/f)!=h:raise ValueError(f"H3_MEASURE hash mismatch {f}")
    return m


def perturb(signal, condition, seed):
    """Fixed synthetic stress test, not a wearable source or data augmentation."""
    rng=np.random.default_rng(seed)
    x=np.asarray(signal,dtype=np.float32).copy();t=np.arange(len(x))/500
    if condition=="white_0p03mv":x+=rng.normal(0,.03,len(x)).astype(np.float32)
    elif condition=="wander_0p15mv":x+=(.15*np.sin(2*np.pi*.33*t+rng.uniform(0,2*np.pi))).astype(np.float32)
    elif condition=="mixed_burst":
        x+=(rng.normal(0,.02,len(x))+.10*np.sin(2*np.pi*.25*t+rng.uniform(0,2*np.pi))).astype(np.float32)
        start=int(rng.integers(0,len(x)-500+1));x[start:start+500]+=rng.normal(0,.10,500).astype(np.float32)
    else:raise ValueError("Unknown stress condition")
    return x


def run(cfg,measure_config,measure_dir,wave_dir,data_dir,run_dir,commit):
    import torch
    import wfdb
    from ecg_core.models.delineation import DelineationNet, masked_loss
    if (cfg["source_fs_hz"],cfg["source_samples"],cfg["epochs"])!=(500,5000,30):
        raise ValueError("Unexpected fixed batch config")
    prior=verify_measure(measure_dir,cfg)
    if prior["identity"]["config"]!=measure_config:raise ValueError("H3_MEASURE config changed")
    old,pred=load_frozen(wave_dir,measure_config)
    source_cfg=old["identity"]["config"]
    if cfg["source_fs_hz"]!=source_cfg["source_fs_hz"] or cfg["source_samples"]!=source_cfg["source_samples"]:
        raise ValueError("Source coordinates mismatch")
    signals,records=load_source(data_dir,source_cfg)
    out=Path(run_dir);out.mkdir(parents=True,exist_ok=False)
    identity=dict(config=cfg,git_commit=commit,source_run_id=source_cfg["source_run_id"],
                  source_split_sha256=source_cfg["source_split_sha256"],prior_wave_run_id=measure_config["wave_run_id"],
                  versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                torch=str(torch.__version__),wfdb=str(wfdb.__version__)),
                  device="cpu",auto_confirm_allowed=False)
    state=dict(identity=identity,status="running",started_utc=utc())
    write_json(out/"run_manifest.json",state)
    progress={s:dict(status="pending") for s in TASKS}
    files=set()
    active=None

    def enter(task):
        nonlocal active
        active=task;progress[task]=dict(status="running",started_utc=utc())
        write_json(out/"task_progress.json",progress);print("BATCH START",task,flush=True)

    def finish(task,artifacts):
        files.update(artifacts)
        progress[task].update(status="complete",completed_utc=utc(),
                              artifact_sha256={f:hash_file(out/f) for f in artifacts})
        write_json(out/"task_progress.json",progress);print("BATCH DONE",task,flush=True)

    try:
        torch.set_num_threads(max(1,min(cfg["cpu_threads"],os.cpu_count() or 1)))
        torch.use_deterministic_algorithms(True)
        enter(TASKS[0])
        sub=prepare_arrays(signals,records,source_cfg)
        features={};anchors={};train_masks={};audit={}
        for split,v in sub.items():
            aa=[];xx=[];mm=[]
            for r in v["records"]:
                x=signals[r["row_index"]]
                a=detect_xqrs(x,cfg["source_fs_hz"])
                xx.append(input_channels(x,a,cfg["anchor_radius_samples"]));aa.append(a)
                target,m=cycle_targets(r,len(x),cfg["peak_radius_samples"])
                mm.append(m)
            features[split]=np.stack(xx);anchors[split]=aa;train_masks[split]=np.stack(mm)
            audit[split]=dict(eligible_records=len(v["records"]),excluded=v["excluded"],
                              anchor_count=sum(len(x) for x in aa),zero_anchor_records=sum(len(x)==0 for x in aa),
                              base_mask_samples=v["mask"].sum((0,2)).astype(int).tolist(),
                              cycle_mask_samples=train_masks[split].sum((0,2)).astype(int).tolist(),
                              anchors_by_record=[dict(record_id=r["record_id"],samples=a.tolist())
                                                 for r,a in zip(v["records"],aa,strict=True)])
        write_json(out/"data_anchor_audit.json",dict(identity=identity,splits=audit))
        finish(TASKS[0],["data_anchor_audit.json"])

        models={};training={}
        def predict(model,x):
            model.eval()
            with torch.inference_mode():
                chunks=[model(torch.from_numpy(x[i:i+cfg["batch_size"]])).sigmoid().cpu().numpy()
                        for i in range(0,len(x),cfg["batch_size"])]
            result=np.concatenate(chunks)
            if not np.isfinite(result).all():raise ValueError("Nonfinite inference")
            return result

        def train_model(name,channels):
            torch.manual_seed(cfg["seed"])
            rng=np.random.default_rng(cfg["seed"])
            model=DelineationNet(channels)
            opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"])
            x=torch.from_numpy(features["train"][:,:channels]);y=torch.from_numpy(sub["train"]["y"])
            masks=torch.from_numpy(train_masks["train"])
            vx=torch.from_numpy(features["validation"][:,:channels])
            vy=torch.from_numpy(sub["validation"]["y"]);vm=torch.from_numpy(train_masks["validation"])
            pos=(y*masks).sum((0,2));neg=((1-y)*masks).sum((0,2))
            if (pos<=0).any():raise ValueError("No training positives")
            weights=(neg/pos).clamp(1,cfg["max_positive_weight"])
            best=float("inf");best_epoch=None;history=[]
            def save(kind,epoch):
                f=out/f"{kind}_{name}.pt";tmp=f.with_suffix(".tmp")
                torch.save(dict(epoch=epoch,model_state=model.state_dict(),channels=channels,config=cfg,
                                source_split_sha256=source_cfg["source_split_sha256"]),tmp);tmp.replace(f)
            for epoch in range(1,cfg["epochs"]+1):
                model.train();losses=[]
                for ii in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/cfg["batch_size"]))):
                    opt.zero_grad(set_to_none=True)
                    loss=masked_loss(model(x[ii]),y[ii],masks[ii],weights,cfg["peak_loss_weight"])
                    if not bool(torch.isfinite(loss)):raise ValueError("Nonfinite training loss")
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
                    losses.append(float(loss.detach()))
                model.eval()
                with torch.inference_mode():
                    logits=torch.cat([model(vx[i:i+cfg["batch_size"]]) for i in range(0,len(vx),cfg["batch_size"])])
                    val=float(masked_loss(logits,vy,vm,weights,cfg["peak_loss_weight"]))
                if not np.isfinite(val):raise ValueError("Nonfinite validation loss")
                if val<best:best=val;best_epoch=epoch;save("best",epoch)
                save("last",epoch)
                history.append(dict(epoch=epoch,train_batch_mean_loss=float(np.mean(losses)),validation_loss=val))
                write_json(out/f"history_{name}.json",history)
                print(f"{name} epoch {epoch}/{cfg['epochs']} train {history[-1]['train_batch_mean_loss']:.5f} val {val:.5f}",flush=True)
            ck=torch.load(out/f"best_{name}.pt",map_location="cpu",weights_only=True)
            if ck["epoch"]!=best_epoch or ck["channels"]!=channels or ck["config"]!=cfg:raise ValueError("Checkpoint identity mismatch")
            model.load_state_dict(ck["model_state"])
            models[name]=(model,channels)
            training[name]=dict(best_epoch=best_epoch,best_validation_loss=best,positive_weights=weights.tolist(),
                                parameters=sum(p.numel() for p in model.parameters()))

        enter(TASKS[1]);train_model("cycle_wave",1)
        finish(TASKS[1],["best_cycle_wave.pt","last_cycle_wave.pt","history_cycle_wave.json"])
        enter(TASKS[2]);train_model("cycle_anchor",2)
        finish(TASKS[2],["best_cycle_anchor.pt","last_cycle_anchor.pt","history_cycle_anchor.json"])

        enter(TASKS[3])
        base=DelineationNet()
        ck=torch.load(Path(wave_dir)/"best.pt",map_location="cpu",weights_only=True)
        if ck["config"]!=source_cfg or ck["epoch"]!=old["selection"]["best_epoch"]:
            raise ValueError("Frozen v1 weights identity mismatch")
        base.load_state_dict(ck["model_state"]);models["v1"]=(base,1)
        val_probs={name:predict(model,features["validation"][:,:channels]) for name,(model,channels) in models.items()}
        def decode_all(probs,aa,trial):
            results=[decode_record(p,a,trial["threshold"],trial["mode"],cfg) for p,a in zip(probs,aa,strict=True)]
            return [x[0] for x in results],[x[1] for x in results]
        trials=[]
        for name,probs in val_probs.items():
            for mode in ("raw","structured"):
                for threshold in cfg["thresholds"]:
                    trial=dict(model=name,mode=mode,threshold=threshold,order=len(trials))
                    c,_=decode_all(probs,anchors["validation"],trial)
                    report,_=evaluate_rows(sub["validation"],c,cfg)
                    trials.append(dict(**trial,objective=rank_report(report),wave_macro_f1=report["waves"]["macro_f1"],
                                       interval_pr_coverage=report["intervals"]["PR"]["reference_correct_coverage"],
                                       interval_qt_coverage=report["intervals"]["QT"]["reference_correct_coverage"]))
        choice=choose_trial(trials)
        selections={name:choose_trial([t for t in trials if t["model"]==name]) for name in models}
        fixed=dict(model="v1",mode="raw",threshold=old["selection"]["threshold"])
        selected=dict(champion=choice,best_by_model=selections,frozen_baseline=fixed,trials=trials,
                      selection_objective="0.5 wave macro F1 + 0.25 PR coverage + 0.25 QT coverage on validation only",
                      training=training,test_used_for_selection=False,external_used_for_selection=False)
        write_json(out/"selection.json",selected)
        finish(TASKS[3],["selection.json"])

        enter(TASKS[4])
        test_probs={name:predict(model,features["test"][:,:channels]) for name,(model,channels) in models.items()}
        methods={"v1_fixed":fixed,**{name+"_selected":t for name,t in selections.items()},"champion":choice}
        internal={};details={}
        for split,probs_by in (("validation",val_probs),("test",test_probs)):
            internal[split]={};details[split]={}
            for name,method in methods.items():
                c,dc=decode_all(probs_by[method["model"]],anchors[split],method)
                report,detail=evaluate_rows(sub[split],c,cfg)
                internal[split][name]=report;details[split][name]=dict(predictions=detail,decoder_counts=dc)
        write_json(out/"internal_evaluation.json",dict(identity=identity,reports=internal,details=details,
                                                      retrospective_exposed_holdout=True))
        stress={}
        for ci,condition in enumerate(("white_0p03mv","wander_0p15mv","mixed_burst")):
            print("Noise stress",condition,flush=True)
            seq=[perturb(signals[r["row_index"]],condition,cfg["seed"]+1000*ci+i) for i,r in enumerate(sub["test"]["records"])]
            aa=[detect_xqrs(x,cfg["source_fs_hz"]) for x in seq]
            xx=np.stack([input_channels(x,a,cfg["anchor_radius_samples"]) for x,a in zip(seq,aa,strict=True)])
            stress[condition]={}
            for name,method in (("v1_fixed",fixed),("champion",choice)):
                model,channels=models[method["model"]]
                c,dc=decode_all(predict(model,xx[:,:channels]),aa,method)
                report,detail=evaluate_rows(sub["test"],c,cfg)
                stress[condition][name]=dict(report=report,detail=detail,decoder_counts=dc)
        write_json(out/"noise_stress.json",dict(identity=identity,synthetic=True,stress=stress))
        finish(TASKS[4],["internal_evaluation.json","noise_stress.json"])

        enter(TASKS[5])
        external_methods={}
        for name,method in (("v1_fixed",fixed),("champion",choice)):
            external_methods[name]=dict(method,channels=models[method["model"]][1])
        def factory(name):
            model,_=models[external_methods[name]["model"]]
            return lambda x:predict(model,x)
        external=run_external(out,cfg,external_methods,wfdb,factory)
        finish(TASKS[5],["external_audit.json","external_predictions.json","external_evaluation.json"]+external["record_artifacts"])

        files.add("task_progress.json")
        metrics=dict(status="complete",identity=identity,task_status=progress,selection=selected,
                     internal_reports=internal,noise_stress={k:{n:v["report"] for n,v in a.items()} for k,a in stress.items()},
                     external=external,artifact_sha256={f:hash_file(out/f) for f in sorted(files)},
                     limitations=["LUDB test already exposed; retrospective internal and synthetic stress only",
                                  "QTDB sparse dual-lead reference vs fixed channel 0, peak recall only; unknown candidates cannot be FP",
                                  "Different QTDB source databases from LUDB; exact subject independence unverified",
                                  "No clinical acceptance, calibrated confidence, real wearable validation or automatic confirmation"])
        write_json(out/"metrics.json",metrics)
        state.update(status="complete",completed_utc=utc(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state)
        print("H3_BATCH_READY_FOR_REVIEW",out,flush=True)
        return metrics
    except Exception as exc:
        if active is not None:
            progress[active].update(status="failed",error=f"{type(exc).__name__}: {exc}")
        write_json(out/"task_progress.json",progress)
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}",failed_task=active)
        write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","measure-config","measure-dir","wave-dir","data-dir","run-dir"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run(read(a.config),read(a.measure_config),a.measure_dir,a.wave_dir,a.data_dir,a.run_dir,commit)


if __name__=="__main__":main()
