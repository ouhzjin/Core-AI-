"""Train and compare H6 candidates on a fixed AFDB record split."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import random
import subprocess

import numpy as np
from ..data.afdb_rhythm import load_dataset,prepare_dataset,sha256,write_json,RR_NAMES,SPLITS
from ..evaluation.rhythm import report,score

HEADS = ("waveform","fusion")


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_save(torch, payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def revision():
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()


def train(c,dataset_dir,run_dir,device="cuda",resume=False):
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import sklearn
    import wfdb
    from ..models.rhythm import RhythmNet

    x,rr,y,idx,m = load_dataset(c,dataset_dir)
    run_dir = Path(run_dir)
    dataset_dir = Path(dataset_dir)
    seed = c["seed"]; t = c["training"]
    if device not in ("cuda","cpu") or (device=="cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested device unavailable; select CPU explicitly")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    dev = torch.device(device)
    tr = idx["train"]; va = idx["validation"]
    scaler = StandardScaler().fit(rr[tr])
    scaled = scaler.transform(rr).astype(np.float32)
    # Missingness indicator is explicit and scales based only on train.
    baseline = LogisticRegression(class_weight="balanced",max_iter=1000,random_state=seed)
    baseline.fit(scaled[tr],y[tr])
    if baseline.classes_.tolist() != [0,1]:
        raise ValueError("Invalid baseline class order")
    counts = np.bincount(y[tr],minlength=2)
    weight = np.sqrt(counts.sum()/counts); weight /= weight.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weight,dtype=torch.float32,device=dev))
    model = RhythmNet(len(RR_NAMES)).to(dev)
    opt = torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    # Dataset tensors live on CPU; only batch tensors enter GPU.
    def loader(indices,shuffle=False,epoch=0):
        d = TensorDataset(torch.from_numpy(x[indices,None,:]),torch.from_numpy(scaled[indices]),torch.from_numpy(y[indices]))
        g = torch.Generator().manual_seed(seed+epoch)
        return DataLoader(d,batch_size=t["batch_size"],shuffle=shuffle,generator=g,num_workers=0)

    def predict(indices):
        model.eval()
        pred = {head:[] for head in HEADS}
        with torch.no_grad():
            for a,b,_ in loader(indices):
                for head,logits in zip(HEADS,model(a.to(dev),b.to(dev))):
                    pred[head].extend(logits.softmax(dim=1)[:,1].cpu().tolist())
        return {h:np.asarray(v,dtype=float) for h,v in pred.items()}

    identity = {"git_commit":revision(),"config":c,"dataset_manifest_sha256":sha256(dataset_dir/"manifest.json"),
                "dataset_sha256":m["data_sha256"],"device":device,
                "versions":{"python":platform.python_version(),"numpy":np.__version__,"torch":str(torch.__version__),
                            "wfdb":wfdb.__version__,"sklearn":sklearn.__version__,
                            "cuda":torch.version.cuda},
                "gpu":torch.cuda.get_device_name(0) if device=="cuda" else None}
    state = {"status":"training","started_utc":now(),"identity":identity,
             "dataset_dir":str(dataset_dir),"parameter_count":sum(p.numel() for p in model.parameters()),
             "selection":"independent best validation macro-F1 per head; earliest tie; fixed .5 threshold",
             "group_identity":m["group_identity"],"reference":m["reference"]}
    last = run_dir/"last.pt"
    history=[]; best={}; first=1
    if resume:
        existing = json.loads((run_dir/"run_manifest.json").read_text())
        if existing["identity"] != identity or existing["status"] == "complete" or not last.is_file():
            raise ValueError("Resume requires matching non-complete run/checkpoint")
        # Trusted self-generated checkpoints only; no external checkpoint is accepted.
        checkpoint = torch.load(last,map_location="cpu",weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(checkpoint["model"]); opt.load_state_dict(checkpoint["optimizer"])
        history,best=checkpoint["history"],checkpoint["best"]
        first=checkpoint["epoch"]+1
        state=existing
        state["status"]="training"
    else:
        run_dir.mkdir(parents=True,exist_ok=False)
    write_json(run_dir/"run_manifest.json",state)
    for ep in range(first,t["epochs"]+1):
        # No stochastic layer; reseed each epoch so interrupted resume is deterministic.
        torch.manual_seed(seed+ep)
        if device=="cuda":
            torch.cuda.manual_seed_all(seed+ep)
        model.train(); loss_sum=0.; n=0
        for a,b,target in loader(tr,True,ep):
            a,b,target=a.to(dev),b.to(dev),target.to(dev)
            opt.zero_grad(set_to_none=True)
            logits=model(a,b)
            loss=sum(criterion(v,target) for v in logits)/len(HEADS)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            loss_sum+=float(loss.item())*len(target);n+=len(target)
        probs=predict(va)
        scores={h:score(y[va],probs[h]) for h in HEADS}
        for h in HEADS:
            f1=scores[h]["macro_f1"]
            if h not in best or f1 > best[h]["macro_f1"]:
                best[h]={"epoch":ep,"macro_f1":f1,"model":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}
        history.append({"epoch":ep,"train_loss":loss_sum/n,"validation":scores})
        atomic_save(torch,{"identity":identity,"epoch":ep,"model":model.state_dict(),
                          "optimizer":opt.state_dict(),"history":history,"best":best},last)
        write_json(run_dir/"history.json",history)
        print("Epoch",ep,"loss",loss_sum/n,"val macro-F1",{h:scores[h]["macro_f1"] for h in HEADS},flush=True)
    if set(best) != set(HEADS):
        raise RuntimeError("No validated checkpoints")
    # Test runs only after model selection, independent checkpoints per head.
    reports={}; prediction_rows=[]
    for s in ("validation","test"):
        q=idx[s]; rows=[m["rows"][i] for i in q]
        predictions={"rr_logistic":baseline.predict_proba(scaled[q])[:,1]}
        for h in HEADS:
            model.load_state_dict(best[h]["model"])
            predictions[h]=predict(q)[h]
        reports[s]={h:report(y[q],p,rows) for h,p in predictions.items()}
        for i,row in enumerate(rows):
            prediction_rows.append({**row,"afib_probability":{h:float(p[i]) for h,p in predictions.items()}})
    support={s:{"record_groups":len(c["split_groups"][s]),"records_with_windows":len({m["rows"][i]["record_id"] for i in idx[s]}),
                "windows_by_class":np.bincount(y[idx[s]],minlength=2).tolist(),
                "rr_valid_windows":int(rr[idx[s],-1].sum())} for s in SPLITS}
    # Store portable scaler and baseline coefficients, no pickle from third parties.
    baseline_parameters={"feature_names":RR_NAMES,"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
                         "coefficients":baseline.coef_.tolist(),"intercept":baseline.intercept_.tolist()}
    for h in HEADS:
        atomic_save(torch,{"identity":identity,"head":h,"epoch":best[h]["epoch"],
                          "model":best[h]["model"],"rr_scaler":baseline_parameters},run_dir/f"best_{h}.pt")
    write_json(run_dir/"baseline.json",baseline_parameters)
    write_json(run_dir/"predictions.json",prediction_rows)
    metrics={"status":"complete","identity":identity,"support":support,"class_names":c["class_names"],
             "class_weights":weight.tolist(),"best_epochs":{h:best[h]["epoch"] for h in HEADS},
             "reports":reports,"threshold":.5,"scope":"Pure sampled 30s windows; not continuous rhythm, AF burden or clinical validation."}
    metrics["artifact_sha256"]={p:sha256(run_dir/p) for p in
        ("last.pt","best_waveform.pt","best_fusion.pt","history.json","predictions.json","baseline.json")}
    write_json(run_dir/"metrics.json",metrics)
    state.update(status="complete",completed_utc=now(),metrics_sha256=sha256(run_dir/"metrics.json"))
    write_json(run_dir/"run_manifest.json",state)
    return metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True,type=Path);p.add_argument("--dataset-dir",required=True,type=Path)
    p.add_argument("--stage",choices=("prepare","train"),required=True)
    p.add_argument("--run-dir",type=Path);p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args(); c=json.loads(a.config.read_text())
    if a.stage=="prepare":
        if a.resume:
            raise ValueError("Dataset preparation does not resume partial cache")
        import wfdb
        prepare_dataset(c,a.dataset_dir,provenance={"git_commit":revision(), "retrieved_utc":now(),
            "python":platform.python_version(),"numpy":np.__version__,"wfdb":wfdb.__version__})
    else:
        if a.run_dir is None:
            p.error("--run-dir is required for training")
        train(c,a.dataset_dir,a.run_dir,a.device,a.resume)

if __name__ == "__main__":
    main()
