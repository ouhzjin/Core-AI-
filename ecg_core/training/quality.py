"""Train a research-only H1 model and compare with classical SQI baseline.

Model selection uses validation only. Test is scored after training, never used
for optimization or threshold selection. Output artifacts stay outside Git.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np

from ecg_core.data.butqdb import (CLASS_NAMES, SPLITS, hash_file, load_dataset,
                                 prepare_dataset, validate_config, write_json)
from ecg_core.evaluation.quality import quality_metrics, by_subject
from ecg_core.evaluation.smoke import _versions
from ecg_core.models.quality_sqi import fit_baseline, export_baseline, features


def runtime_versions():
    from importlib.metadata import version, PackageNotFoundError
    versions = _versions()
    try:
        versions["scikit-learn"] = version("scikit-learn")
    except PackageNotFoundError:
        versions["scikit-learn"] = None
    return versions


def clean_revision() -> str:
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    dirty = subprocess.check_output(["git","status","--porcelain"],text=True).strip()
    if dirty:
        raise RuntimeError("Research run requires a clean Git checkout. Commit and review modifications first.")
    return revision


def split_arrays(signals, rows):
    result = {}
    for split in SPLITS:
        selected = [i for i,r in enumerate(rows) if r["split"] == split]
        result[split] = (signals[selected], np.array([rows[i]["label"] for i in selected],dtype=np.int64),
                         [rows[i] for i in selected])
    return result


def atomic_torch_save(torch, data, path):
    temp = path.with_name(path.name+".tmp")
    torch.save(data,temp)
    temp.replace(path)


def ckpt_model(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def evaluate_model(torch, model, x, batch_size, device):
    model.eval()
    pieces = []
    with torch.inference_mode():
        for a in range(0,len(x),batch_size):
            batch = torch.from_numpy(x[a:a+batch_size,None,:]).to(device)
            logits = model(batch)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite inference")
            pieces.append(torch.softmax(logits,dim=-1).cpu().numpy())
    return np.concatenate(pieces,axis=0)


def metric_record(y, probabilities, rows):
    pred = probabilities.argmax(axis=1)
    return {"overall":quality_metrics(y,pred),"by_subject":by_subject(y,pred,rows)}


def prediction_rows(rows, y, probs):
    result = []
    for r, ref, prob in zip(rows,y,probs):
        result.append({"record_id":r["record_id"],"patient_group":r["patient_group"],
                       "source_start":r["source_start"],"source_end_exclusive":r["source_end_exclusive"],
                       "source_fs_hz":r["source_fs_hz"],"reference_class":int(ref)+1,
                       "predicted_class":int(prob.argmax())+1,
                       "class_probabilities":[float(v) for v in prob]})
    return result


def validate_training(config):
    t = config["training"]
    for k, low, high in (("epochs",1,50),("batch_size",1,128),("channels",8,128)):
        if not isinstance(t[k],int) or not low <= t[k] <= high:
            raise ValueError(f"Invalid {k}")
    if not 0 < t["learning_rate"] <= .01 or not 0 <= t["weight_decay"] <= .1:
        raise ValueError("Invalid learning rate or weight decay")


def train(config, dataset_path, out, commit, device_name="cuda", resume=False):
    import torch
    from ecg_core.models.quality import H1QualityNet
    validate_config(config)
    validate_training(config)
    signals, rows, manifest = load_dataset(dataset_path)
    # Dataset selection config must match exactly; no silent split changes.
    if manifest["config"] != config:
        raise ValueError("Dataset config and training config differ")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select GPU in Colab; CPU is explicit (--device cpu).")
    device = torch.device(device_name)
    versions = runtime_versions()
    identity = {
        "schema_version": "1.0", "purpose": config["purpose"], "git_commit":commit,
        "dataset_manifest_sha256":hash_file(Path(dataset_path)/"manifest.json"),
        "dataset_data_sha256":manifest["window_data_sha256"], "split_sha256":manifest["split_sha256"], "config":config,
        "label_version":manifest["label_version"], "model_version":"h1_pooled_m0_encoder_v1",
        "packages":versions, "python":sys.version, "platform":platform.platform(),
        "device":str(device), "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None
    }
    out = Path(out)
    if resume:
        if (out/"metrics.json").exists():
            raise ValueError("This run already has final metrics; create a new experiment to change settings")
        if not (out/"last.pt").is_file():
            raise FileNotFoundError("No completed epoch checkpoint to resume")
    else:
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/"run_manifest.json", {**identity,"status":"running",
                   "created_utc":datetime.now(timezone.utc).isoformat(),
                   "dataset_dir":str(dataset_path),"dataset_summary":manifest["split_summary"],
                   "warning":"Research pilot with class-capped homogeneous windows; not clinical evidence."})
    parts = split_arrays(signals,rows)
    xtr,ytr,_ = parts["train"]
    xv,yv,rv = parts["validation"]
    xt,yt,rt = parts["test"]
    t = config["training"]
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True,warn_only=True)
    model = H1QualityNet(t["channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    counts = np.bincount(ytr,minlength=3)
    weights = torch.tensor(len(ytr)/(3*counts),dtype=torch.float32,device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    history, start_epoch, best_score, best_epoch, best_state = [],0,-1.0,0,None
    if resume:
        # Only open our own trusted checkpoint, not a third-party model file.
        state = torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint provenance mismatch: code/config/data/dependencies/device must match")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        history = state["history"]; start_epoch = state["completed_epoch"]
        best_score=state["best_score"]; best_epoch=state["best_epoch"]; best_state=state["best_model"]
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming after epoch {start_epoch}",flush=True)
    print(f"Training H1 on {device}; {len(xtr)} train / {len(xv)} validation / {len(xt)} held-out test windows",flush=True)
    start_time = time.monotonic()
    for epoch in range(start_epoch,t["epochs"]):
        model.train()
        # Reproducible order from epoch seed; no worker RNG or mutable dataset state.
        generator = torch.Generator().manual_seed(seed+epoch)
        order = torch.randperm(len(xtr),generator=generator).numpy()
        total_loss = 0.0
        for a in range(0,len(order),t["batch_size"]):
            idx = order[a:a+t["batch_size"]]
            x = torch.from_numpy(xtr[idx,None,:]).to(device)
            y = torch.from_numpy(ytr[idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x),y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.0,error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach().cpu())*len(idx)
        probabilities = evaluate_model(torch,model,xv,t["batch_size"],device)
        validation = quality_metrics(yv,probabilities.argmax(axis=1))
        score = validation["macro_f1_reference_present"]
        if score > best_score:
            best_score=score; best_epoch=epoch+1; best_state=ckpt_model(model)
        row = {"epoch":epoch+1,"train_weighted_loss":total_loss/len(xtr),
               "validation_macro_f1_reference_present":score,
               "validation_missing_reference_classes":validation["missing_reference_classes"],
               "validation":validation}
        history.append(row)
        state = {"identity":identity,"completed_epoch":epoch+1, "model":ckpt_model(model),
                 "optimizer":optimizer.state_dict(),"history":history,"best_score":best_score,
                 "best_epoch":best_epoch,"best_model":best_state,"torch_rng":torch.get_rng_state(),
                 "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else []}
        atomic_torch_save(torch,state,out/"last.pt")
        write_json(out/"history.json",{"epochs":history,"best_epoch":best_epoch})
        print(f"Epoch {epoch+1}/{t['epochs']} loss={row['train_weighted_loss']:.5f} val macro-F1={score:.4f}",flush=True)
    if best_state is None:
        raise RuntimeError("No best model selected")
    model.load_state_dict(best_state)
    # Save a standalone, versioned state_dict. Not a deployment artifact.
    atomic_torch_save(torch,{"identity":identity,"state_dict":best_state,
                           "class_names":list(CLASS_NAMES),"best_epoch":best_epoch},out/"best_model.pt")
    val_model = evaluate_model(torch,model,xv,t["batch_size"],device)
    # Final held-out evaluation only. No test metrics feed training/model selection.
    test_model = evaluate_model(torch,model,xt,t["batch_size"],device)
    baseline = fit_baseline(xtr,ytr)
    val_sqi = baseline.predict_proba(features(xv))
    test_sqi = baseline.predict_proba(features(xt))
    if not np.array_equal(baseline.classes_,[0,1,2]):
        raise RuntimeError("Baseline class mapping changed")
    write_json(out/"sqi_baseline.json",export_baseline(baseline))
    predictions = {s:{"neural":prediction_rows(r,y,p),"sqi":prediction_rows(r,y,b)}
                   for s,y,r,p,b in (("validation",yv,rv,val_model,val_sqi),("test",yt,rt,test_model,test_sqi))}
    write_json(out/"predictions.json",predictions)
    report = {
        **identity, "status":"passed", "best_epoch":best_epoch,
        "epochs_completed":t["epochs"], "parameter_count":sum(p.numel() for p in model.parameters()),
        "selection_metric":"validation_macro_f1_reference_present",
        "train_class_counts":counts.tolist(),"train_class_weights":weights.cpu().tolist(),
        "split_summary":manifest["split_summary"],"elapsed_this_session_seconds":time.monotonic()-start_time,
        "neural":{"validation":metric_record(yv,val_model,rv),"test":metric_record(yt,test_model,rt)},
        "sqi":{"validation":metric_record(yv,val_sqi,rv),"test":metric_record(yt,test_sqi,rt)},
        "limitations":["Small single-source, subject-held-out pilot; no external validation",
                       "Class-capped homogeneous windows; not prevalence representative",
                       "Mixed/unknown/nonfinite windows omitted from training and scored subset",
                       "No noise-type, rhythm-usability, or clinical task-specific labels",
                       "Raw softmax probabilities are not calibrated; no operational rejection threshold",
                       "No full-length or streaming evaluation; not a clinical model."]
    }
    write_json(out/"metrics.json",report)
    run_manifest=json.loads((out/"run_manifest.json").read_text(encoding="utf-8"))
    write_json(out/"run_manifest.json",{**run_manifest,"status":"passed","best_epoch":best_epoch,
                                       "completed_utc":datetime.now(timezone.utc).isoformat()})
    print("M1_H1_TRAINING_COMPLETE",flush=True)
    print("REPORT_PATH:",out/"metrics.json",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","train"))
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--dataset-dir",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    config=json.loads(a.config.read_text(encoding="utf-8"))
    commit=clean_revision()
    if a.stage=="prepare":
        manifest=prepare_dataset(config,a.dataset_dir,commit,runtime_versions())
        print("M1_DATASET_PREPARED",flush=True)
        print("DATASET_MANIFEST:",a.dataset_dir/"manifest.json",flush=True)
        print(json.dumps(manifest["split_summary"],indent=2),flush=True)
    else:
        if a.run_dir is None:
            parser.error("--run-dir required for train")
        try:
            train(config,a.dataset_dir,a.run_dir,commit,a.device,a.resume)
        except Exception as exc:
            if a.run_dir.is_dir() and (a.run_dir/"run_manifest.json").is_file() and not (a.run_dir/"metrics.json").exists():
                write_json(a.run_dir/"last_error.json",{"status":"failed","error":f"{type(exc).__name__}: {exc}"})
            raise


if __name__=="__main__":
    main()
