"""Train H2 dense QRS localization; compare with XQRS on identical source scope."""
import argparse,json,sys,time,platform
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from ecg_core.data.mitdb_qrs import (prepare_dataset,load_dataset,validate_config,SPLITS)
from ecg_core.data.butqdb import hash_file,write_json
from ecg_core.evaluation.qrs import detect_xqrs
from ecg_core.evaluation.qrs_pilot import window_starts,stitch_probabilities,decode_qrs,evaluate
from ecg_core.training.quality import runtime_versions,clean_revision,atomic_torch_save,ckpt_model


def validate_training(cfg):
    t=cfg["training"]
    for k,lo,hi in (("epochs",1,50),("batch_size",1,64),("channels",8,64)):
        if not isinstance(t[k],int) or not lo<=t[k]<=hi:
            raise ValueError(f"Invalid {k}")
    if not 0<t["learning_rate"]<=.01 or not 0<=t["weight_decay"]<=.1:
        raise ValueError("Invalid optimizer configuration")


def infer_record(torch,model,a,cfg,device):
    x=a["work"];width=cfg["window_seconds"]*cfg["work_sampling_rate_hz"]
    stride=cfg["stride_seconds"]*cfg["work_sampling_rate_hz"]
    starts=window_starts(len(x),width,stride);pieces=[];batch=cfg["training"]["batch_size"]
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(starts),batch):
            inputs=np.stack([x[s:s+width] for s in starts[i:i+batch]])[:,None,:]
            p=torch.sigmoid(model(torch.from_numpy(inputs).to(device))).cpu().numpy()
            if not np.isfinite(p).all():
                raise RuntimeError("Nonfinite neural prediction")
            pieces.extend(p)
    return stitch_probabilities(len(x),starts,pieces)


def infer_split(torch,model,records,cfg,device):
    return {rid:infer_record(torch,model,a,cfg,device) for rid,(a,_) in records.items()}


def decode_split(records,probs,threshold,cfg):
    return {rid:decode_qrs(probs[rid],threshold,cfg["refractory_ms"],len(a["raw"]))
            for rid,(a,_) in records.items()}


def choose_threshold(records,probs,cfg):
    """Pass validation records only; deterministic ties prefer closest to 0.5."""
    candidates=[]
    for thr in cfg["threshold_grid"]:
        pred=decode_split(records,probs,thr,cfg)
        score=evaluate(records,pred,cfg["validation_selection_tolerance_ms"])["aggregate"]
        if score["f1"] is None:
            raise ValueError("No validation references")
        candidates.append({"threshold":thr,"f1":score["f1"],"sensitivity":score["sensitivity"],"ppv":score["ppv"]})
    best=max(candidates,key=lambda r:(r["f1"],-abs(r["threshold"]-.5),r["threshold"]))
    return best,candidates


def train(cfg,dataset_dir,out,commit,device_name="cuda",resume=False):
    import torch
    from ecg_core.models.qrs import H2QRSNet,masked_qrs_loss
    validate_config(cfg);validate_training(cfg)
    all_records,m=load_dataset(dataset_dir)
    if cfg!=m["config"]:
        raise ValueError("Data and training configuration mismatch")
    if device_name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available: select GPU, or explicitly --device cpu")
    device=torch.device(device_name)
    identity={"purpose":cfg["purpose"],"schema_version":"1.0","git_commit":commit,
              "dataset_manifest_sha256":hash_file(Path(dataset_dir)/"manifest.json"),"data_sha256":m["data_sha256"],
              "split_sha256":m["split_sha256"],"config":cfg,"label_version":m["label_version"],
              "model_version":"h2_dense_residual_v1","packages":runtime_versions(),"python":sys.version,
              "platform":platform.platform(),"device":str(device),
              "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None}
    out=Path(out)
    if resume:
        if (out/"metrics.json").exists() or not (out/"last.pt").is_file():
            raise ValueError("Completed or missing checkpoint; do not overwrite")
    else:
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/"run_manifest.json",{**identity,"status":"running","dataset_summary":m["summary"],
                   "dataset_dir":str(dataset_dir),"created_utc":datetime.now(timezone.utc).isoformat()})
    parts={s:{rid:(a,r) for rid,(a,r) in all_records.items() if r["split"]==s} for s in SPLITS}
    tr,va,te=(parts[s] for s in SPLITS)
    t=cfg["training"];seed=cfg["seed"];width=cfg["window_seconds"]*cfg["work_sampling_rate_hz"]
    stride=cfg["stride_seconds"]*cfg["work_sampling_rate_hz"]
    train_windows=[]
    for rid,(a,_) in tr.items():
        for s in window_starts(len(a["work"]),width,stride):
            if a["work_valid"][s:s+width].any():
                train_windows.append((rid,s))
    pos=sum(int(a["target"][a["work_valid"]].sum()) for a,_ in tr.values())
    total=sum(int(a["work_valid"].sum()) for a,_ in tr.values())
    if not 0<pos<total or not train_windows:
        raise ValueError("Degenerate training labels")
    pos_weight=float(min((total-pos)/pos,30.0))
    pweight=torch.tensor(pos_weight,dtype=torch.float32,device=device)
    torch.manual_seed(seed);np.random.seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    model=H2QRSNet(t["channels"]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    best_score=-1.;best_state=None;best_epoch=0;best_threshold=None;history=[];start=0
    if resume:
        state=torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        if state["identity"]!=identity:
            raise ValueError("Resume requires matching code, dataset, config and environment")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        best_score=state["best_score"];best_state=state["best_model"];best_epoch=state["best_epoch"]
        best_threshold=state["best_threshold"];history=state["history"];start=state["completed_epoch"]
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    print("Training windows",len(train_windows),"positive samples",pos,"valid samples",total,"pos_weight",pos_weight,flush=True)
    clock=time.monotonic()
    for epoch in range(start,t["epochs"]):
        model.train();rng=np.random.default_rng(seed+epoch);order=rng.permutation(len(train_windows))
        loss_sum=0.
        for i in range(0,len(order),t["batch_size"]):
            batch=[train_windows[int(j)] for j in order[i:i+t["batch_size"]]]
            def arr(key):
                return np.stack([tr[r][0][key][s:s+width] for r,s in batch])
            x=torch.from_numpy(arr("work")[:,None,:]).to(device)
            target=torch.from_numpy(arr("target")).to(device)
            mask=torch.from_numpy(arr("work_valid")).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=masked_qrs_loss(model(x),target,mask,pweight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step();loss_sum+=float(loss.detach().cpu())*len(batch)
        probs=infer_split(torch,model,va,cfg,device);best,candidates=choose_threshold(va,probs,cfg)
        if best["f1"]>best_score:
            best_score=best["f1"];best_epoch=epoch+1;best_state=ckpt_model(model);best_threshold=best["threshold"]
        row={"epoch":epoch+1,"train_loss":loss_sum/len(train_windows),"validation_best":best,"validation_grid":candidates}
        history.append(row)
        atomic_torch_save(torch,{"identity":identity,"completed_epoch":epoch+1,"model":ckpt_model(model),
                                "optimizer":optimizer.state_dict(),"best_model":best_state,"best_score":best_score,
                                "best_epoch":best_epoch,"best_threshold":best_threshold,"history":history,
                                "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else []},out/"last.pt")
        write_json(out/"history.json",{"epochs":history,"best_epoch":best_epoch,"best_threshold":best_threshold})
        print(f"Epoch {epoch+1}/{t['epochs']} loss={row['train_loss']:.5f} val F1@50ms={best['f1']:.4f} threshold={best['threshold']}",flush=True)
    if best_state is None:
        raise RuntimeError("No best model")
    model.load_state_dict(best_state)
    atomic_torch_save(torch,{"identity":identity,"state_dict":best_state,"best_epoch":best_epoch,
                            "threshold":best_threshold,"refractory_ms":cfg["refractory_ms"]},out/"best_model.pt")
    # Final test data never feeds checkpoint or threshold selection.
    predictions={};evaluation={"neural":{},"xqrs":{}}
    for s,records in (("validation",va),("test",te)):
        probs=infer_split(torch,model,records,cfg,device)
        neural=decode_split(records,probs,best_threshold,cfg)
        xqrs={rid:detect_xqrs(a["raw"],cfg["source_sampling_rate_hz"]) for rid,(a,_) in records.items()}
        predictions[s]={"neural":{rid:v.tolist() for rid,v in neural.items()},"xqrs":{rid:v.tolist() for rid,v in xqrs.items()}}
        for method,pred in (("neural",neural),("xqrs",xqrs)):
            evaluation[method][s]={str(tol):evaluate(records,pred,tol) for tol in cfg["tolerances_ms"]}
    write_json(out/"predictions.json",predictions)
    report={**identity,"status":"passed","best_epoch":best_epoch,"best_threshold":best_threshold,
            "epochs_completed":t["epochs"],"selection_metric":"validation micro F1 at 50 ms",
            "training_window_count":len(train_windows),"pos_weight":pos_weight,
            "parameter_count":sum(p.numel() for p in model.parameters()),"dataset_summary":m["summary"],
            "elapsed_this_session_seconds":time.monotonic()-clock,**evaluation,
            "limitations":["First 300 seconds per included recording; record 207 excluded; one native lead index 0",
                          "Fixed 500 ms record-edge and ambiguous-annotation masks; report coverage",
                          "Reference matching not certified EC57; decoder 200 ms refractory can miss fast beats",
                          "No H1 gating, no beat classification, no streaming/deployment or independent external validation."]}
    write_json(out/"metrics.json",report)
    run=json.loads((out/"run_manifest.json").read_text())
    write_json(out/"run_manifest.json",{**run,"status":"passed","best_epoch":best_epoch,"completed_utc":datetime.now(timezone.utc).isoformat()})
    print("M1_H2_TRAINING_COMPLETE",out/"metrics.json",flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","train"));p.add_argument("--config",required=True,type=Path)
    p.add_argument("--dataset-dir",required=True,type=Path);p.add_argument("--run-dir",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda");p.add_argument("--resume",action="store_true")
    a=p.parse_args();cfg=json.loads(a.config.read_text());commit=clean_revision()
    if a.stage=="prepare":
        m=prepare_dataset(cfg,a.dataset_dir,commit,runtime_versions())
        print("H2_DATASET_PREPARED",json.dumps(m["summary"],indent=2),flush=True)
    else:
        if a.run_dir is None:
            p.error("--run-dir required")
        try:
            train(cfg,a.dataset_dir,a.run_dir,commit,a.device,a.resume)
        except Exception as exc:
            if a.run_dir.is_dir() and (a.run_dir/"run_manifest.json").is_file() and not (a.run_dir/"metrics.json").exists():
                write_json(a.run_dir/"last_error.json",{"status":"failed","error":f"{type(exc).__name__}: {exc}"})
            raise


if __name__=="__main__":
    main()
