"""H4 reference-centred six-class training + optional frozen H2 cascade analysis."""
import argparse,json,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.data.beat import (build_oracle_dataset,validate_config,inventory,extract_record,RR_FEATURE_NAMES)
from ecg_core.data.butqdb import hash_file,write_json
from ecg_core.evaluation.beat import classification_metrics,by_subject,cascade_scores,aggregate_cascade
from ecg_core.models.beat_baseline import fit_baseline,baseline_probabilities,export_baseline
from ecg_core.training.quality import runtime_versions,clean_revision,atomic_torch_save,ckpt_model


def check_h2_run(h2_dir,dataset_dir,manifest):
    """Frozen held-out predicted locations, never used to train H4."""
    if h2_dir is None:return None
    h2_dir=Path(h2_dir)
    metrics=json.loads((h2_dir/"metrics.json").read_text(encoding="utf-8"))
    if (metrics["status"]!="passed" or metrics["purpose"]!="h2_qrs_research_pilot"
        or metrics["dataset_manifest_sha256"]!=hash_file(Path(dataset_dir)/"manifest.json")
        or metrics["data_sha256"]!=manifest["data_sha256"]
        or metrics["split_sha256"]!=manifest["split_sha256"]):
        raise ValueError("Frozen H2 result does not match this dataset/cache")
    return {"git_commit":metrics["git_commit"],"model_version":metrics["model_version"],
            "best_epoch":metrics["best_epoch"],"threshold":metrics["best_threshold"],
            "metrics_sha256":hash_file(h2_dir/"metrics.json"),
            "predictions_sha256":hash_file(h2_dir/"predictions.json")}


def infer(torch,model,x,rr,active,batch_size,device):
    from ecg_core.models.beat import active_logits
    model.eval();probs=[];embeddings=[]
    with torch.inference_mode():
        for i in range(0,len(x),batch_size):
            a=torch.from_numpy(x[i:i+batch_size,None,:]).to(device)
            b=torch.from_numpy(rr[i:i+batch_size]).to(device)
            out=model(a,b)
            logits=active_logits(out["logits"],active)
            p=torch.softmax(logits,dim=1)
            if not torch.isfinite(p).all() or not torch.isfinite(out["embedding"]).all():
                raise RuntimeError("Nonfinite H4 inference")
            probs.append(p.cpu().numpy());embeddings.append(out["embedding"].cpu().numpy())
    if not len(x):return np.empty((0,len(BEAT_CLASSES)),dtype=np.float32),np.empty((0,128),dtype=np.float32)
    return np.concatenate(probs),np.concatenate(embeddings)


def metrics_for(y,p,rows,active):
    pred=p.argmax(axis=1)
    return {"overall":classification_metrics(y,pred,active),"by_subject":by_subject(y,pred,rows,active)}


def prediction_rows(rows,p):
    return [{**r,"predicted_class":BEAT_CLASSES[int(v.argmax())],
             "class_probabilities":[float(q) for q in v]} for r,v in zip(rows,p)]


def evaluate_cascade(torch,model,records,h2_dir,active,active_np,cfg,device):
    """Compare both frozen H2 detectors with the same fixed H4 classifier."""
    data=json.loads((Path(h2_dir)/"predictions.json").read_text(encoding="utf-8"))
    h2_metrics=json.loads((Path(h2_dir)/"metrics.json").read_text(encoding="utf-8"))
    result={};predictions={}
    for method in ("xqrs","neural"):
        result[method]={};predictions[method]={}
        for split in ("validation","test"):
            verified={rid:(a,r) for rid,(a,r) in records.items() if r["split"]==split}
            expected=data[split][method]
            if set(expected)!=set(verified):
                raise ValueError("H2 prediction record inventory mismatch")
            all_rows=[];record_results={};predictions[method][split]={};groups={}
            for rid,(a,r) in verified.items():
                raw_pred=np.asarray(expected[rid])
                if raw_pred.ndim!=1 or (len(raw_pred) and not np.issubdtype(raw_pred.dtype,np.integer)):
                    raise ValueError("Invalid H2 native coordinate values")
                positions=raw_pred.astype(np.int64)
                x,rr,_,rows,excluded=extract_record(a,r,positions,cfg)
                # Fixed research source mask/edge guard, no H4 or H1 filtering.
                if excluded["incomplete_crop"]:
                    raise ValueError("Unexpected incomplete crop inside H2 score scope")
                p,_=infer(torch,model,x,rr,active,cfg["training"]["batch_size"],device)
                cls=p.argmax(axis=1) if len(p) else np.empty(0,dtype=np.int64)
                src=np.array([row["source_sample"] for row in rows],dtype=np.int64)
                score=cascade_scores(a,src,cls,active_np,cfg["cascade_tolerance_ms"])
                all_rows.append(score)
                groups.setdefault(r["patient_group"],[]).append(score)
                record_results[rid]={**aggregate_cascade([score],active_np),"excluded_predictions":excluded}
                predictions[method][split][rid]=prediction_rows(rows,p)
            overall=aggregate_cascade(all_rows,active_np)
            prior=h2_metrics[method][split][str(cfg["cascade_tolerance_ms"])]["aggregate"]
            if any(overall["location_"+k]!=prior[k] for k in ("tp","fp","fn")):
                raise ValueError(f"H2 cascade location counts do not reproduce frozen metrics: {method}/{split}")
            result[method][split]={"overall":overall,"records":record_results,
                                  "by_subject":{g:aggregate_cascade(v,active_np) for g,v in sorted(groups.items())}}
    return result,predictions


def train(cfg,dataset_dir,run_dir,commit,device_name="cuda",resume=False,h2_dir=None):
    import torch
    from ecg_core.models.beat import H4BeatNet,active_logits
    validate_config(cfg)
    parts,records,manifest,exclusions=build_oracle_dataset(dataset_dir,cfg)
    counts=np.bincount(parts["train"][2],minlength=len(BEAT_CLASSES))
    active_np=counts>0
    if int(active_np.sum())<2:raise ValueError("Fewer than two supervised train classes")
    h2_identity=check_h2_run(h2_dir,dataset_dir,manifest)
    if device_name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: select GPU or explicitly --device cpu")
    device=torch.device(device_name);active=torch.as_tensor(active_np,dtype=torch.bool,device=device)
    ident={"schema_version":"1.0","purpose":cfg["purpose"],"git_commit":commit,"config":cfg,
           "dataset_manifest_sha256":hash_file(Path(dataset_dir)/"manifest.json"),
           "dataset_data_sha256":manifest["data_sha256"],"split_sha256":manifest["split_sha256"],
           "label_version":manifest["label_version"],"model_version":"h4_morph_rr_v1",
           "classes":list(BEAT_CLASSES),"rr_features":list(RR_FEATURE_NAMES),
           "active_train_classes":[c for i,c in enumerate(BEAT_CLASSES) if active_np[i]],
           "packages":runtime_versions(),"python":sys.version,"platform":platform.platform(),
           "device":str(device),"gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
           "frozen_h2":h2_identity}
    out=Path(run_dir);inv=inventory(parts)
    if resume:
        if (out/"metrics.json").exists() or not (out/"last.pt").is_file():
            raise ValueError("Completed or missing checkpoint; do not overwrite")
    else:
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/"run_manifest.json",{**ident,"status":"running","created_utc":datetime.now(timezone.utc).isoformat(),
                   "dataset_dir":str(dataset_dir),"dataset_inventory":inv,"reference_exclusions":exclusions})
    t=cfg["training"];seed=cfg["seed"]
    x,rr,y,_=parts["train"];xv,rv,yv,rowsv=parts["validation"];xt,rt,yt,rowst=parts["test"]
    # Class activity and weights determined from train alone. A class absent in
    # training is explicitly unavailable, never silently mapped to U or N.
    weights=np.zeros(len(BEAT_CLASSES),dtype=np.float32)
    weights[active_np]=1/np.sqrt(counts[active_np])
    weights[active_np]/=weights[active_np].mean()
    w=torch.as_tensor(weights,dtype=torch.float32,device=device)
    torch.manual_seed(seed);np.random.seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    model=H4BeatNet(t["channels"],t["embedding_dim"]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    history=[];start=0;best_epoch=0;best_score=-1.;best_state=None
    if resume:
        state=torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        if state["identity"]!=ident:raise ValueError("Resume provenance mismatch")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        history=state["history"];start=state["completed_epoch"];best_epoch=state["best_epoch"]
        best_score=state["best_score"];best_state=state["best_model"]
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(state["cuda_rng"])
    print("Class counts",inv,flush=True);print("Trained classes",ident["active_train_classes"],flush=True)
    clock=time.monotonic()
    for epoch in range(start,t["epochs"]):
        model.train();order=np.random.default_rng(seed+epoch).permutation(len(y));total=0.
        for j in range(0,len(y),t["batch_size"]):
            idx=order[j:j+t["batch_size"]]
            a=torch.from_numpy(x[idx,None,:]).to(device);b=torch.from_numpy(rr[idx]).to(device)
            target=torch.from_numpy(y[idx]).to(device);optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(active_logits(model(a,b)["logits"],active),target,weight=w)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite H4 objective")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step();total+=float(loss.detach().cpu())*len(idx)
        p,_=infer(torch,model,xv,rv,active,t["batch_size"],device)
        v=classification_metrics(yv,p.argmax(axis=1),active_np)
        score=v["macro_f1_reference_present"]
        if score>best_score:
            best_score=score;best_epoch=epoch+1;best_state=ckpt_model(model)
        row={"epoch":epoch+1,"train_weighted_loss":total/len(y),
             "validation_macro_f1_reference_present":score,"validation":v}
        history.append(row)
        atomic_torch_save(torch,{"identity":ident,"completed_epoch":epoch+1,"model":ckpt_model(model),
                                "optimizer":optimizer.state_dict(),"best_model":best_state,"best_epoch":best_epoch,
                                "best_score":best_score,"history":history,"torch_rng":torch.get_rng_state(),
                                "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else []},out/"last.pt")
        write_json(out/"history.json",{"epochs":history,"best_epoch":best_epoch})
        print(f"Epoch {epoch+1}/{t['epochs']} loss={row['train_weighted_loss']:.5f} val macro-F1={score:.4f}",flush=True)
    if best_state is None:raise RuntimeError("No selected model")
    model.load_state_dict(best_state)
    atomic_torch_save(torch,{"identity":ident,"state_dict":best_state,"best_epoch":best_epoch,
                            "active_train_classes":ident["active_train_classes"]},out/"best_model.pt")
    baseline=fit_baseline(x,rr,y,seed)
    write_json(out/"morph_rr_baseline.json",export_baseline(baseline))
    oracle={"neural":{},"baseline":{}};predictions={};embedding_arrays={};embedding_index={}
    # Export reference-centered embeddings by split; H5 cannot fit/tune on held-out embeddings.
    for split,(a,b,c,rows) in parts.items():
        p,embedding=infer(torch,model,a,b,active,t["batch_size"],device)
        embedding_arrays[split]=embedding
        embedding_index[split]=[{"record_id":r["record_id"],"patient_group":r["patient_group"],
                                 "source_sample":r["source_sample"],"reference_class":r["reference_class"]} for r in rows]
        if split=="train":continue
        base=baseline_probabilities(baseline,a,b,len(BEAT_CLASSES))
        oracle["neural"][split]=metrics_for(c,p,rows,active_np)
        oracle["baseline"][split]=metrics_for(c,base,rows,active_np)
        predictions[split]={"neural":prediction_rows(rows,p),"baseline":prediction_rows(rows,base)}
    np.savez_compressed(out/"morph_embeddings.npz",**embedding_arrays)
    write_json(out/"morph_embedding_index.json",{"class_order":list(BEAT_CLASSES),"split_rows":embedding_index,
              "embedding_sha256":hash_file(out/"morph_embeddings.npz"),"model_version":ident["model_version"]})
    write_json(out/"oracle_predictions.json",predictions)
    cascade=None
    if h2_identity is not None:
        cascade,cascade_predictions=evaluate_cascade(torch,model,records,h2_dir,active,active_np,cfg,device)
        write_json(out/"cascade_predictions.json",cascade_predictions)
    report={**ident,"status":"passed","dataset_inventory":inv,"reference_exclusions":exclusions,
            "best_epoch":best_epoch,"epochs_completed":t["epochs"],"parameter_count":sum(p.numel() for p in model.parameters()),
            "train_class_weights":weights.tolist(),"selection_metric":"validation oracle macro-F1 over reference-present classes",
            "oracle":oracle,"cascade":cascade,"elapsed_this_session_seconds":time.monotonic()-clock,
            "limitations":["Project-local six-class map, not EC57 mapping nor clinical diagnoses",
                           "Reference-centered oracle uses true beat points and RR; not end-to-end performance",
                           "Frozen XQRS and neural H2 predictions are scored separately at 50ms with unmatched detections counted; H2 test results already reviewed",
                           "Classes absent in training are unavailable, raw probabilities uncalibrated",
                           "First 300s/source lead0 with H2 source mask, no external or continuous-device validation",
                           "Offline prev/next RR, no validated real-time causal or H1-based gate"]}
    write_json(out/"metrics.json",report)
    previous=json.loads((out/"run_manifest.json").read_text())
    write_json(out/"run_manifest.json",{**previous,"status":"passed","best_epoch":best_epoch,"completed_utc":datetime.now(timezone.utc).isoformat()})
    print("H4_TRAINING_COMPLETE",out/"metrics.json",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--dataset-dir",type=Path,required=True)
    parser.add_argument("--run-dir",required=True,type=Path)
    parser.add_argument("--h2-run-dir",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args();cfg=json.loads(a.config.read_text());commit=clean_revision()
    try:train(cfg,a.dataset_dir,a.run_dir,commit,a.device,a.resume,a.h2_run_dir)
    except Exception as exc:
        if a.run_dir.is_dir() and (a.run_dir/"run_manifest.json").is_file() and not (a.run_dir/"metrics.json").exists():
            write_json(a.run_dir/"last_error.json",{"status":"failed","error":f"{type(exc).__name__}: {exc}"})
        raise


if __name__=="__main__":main()
