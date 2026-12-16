"""Frozen H6 -> bounded continuous H7 AF candidate events. No clinical diagnosis."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import subprocess
from collections import defaultdict

import numpy as np
from ..data.afdb_rhythm import (bad_signal,rr_features,rhythm_intervals,sha256,write_json, RR_NAMES)
from ..data.contracts import to_mv
from .h6_audit import audit_h6,read_json,scale_rr,logistic_probabilities
from .events import (METHODS,excerpt_ranges,window_starts,fuse_tiles,decode_states,score_excerpt,
                     aggregate,select_rule,clipped_reference)


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_config(c):
    if (c["schema_version"],c["purpose"],c["window_seconds"],c["hop_seconds"],
        c["excerpt_seconds"],c["excerpts_per_record"],c["event_iou"]) != (
        "0.1.0","h7_af_event_candidate_pilot",30,15,3600,3,.5):
        raise ValueError("Unsupported H7 protocol")
    if not 1<=c["batch_size"]<=64 or not c["rules"] or c["rules"][0]!={"id":"fixed_0p5","enter":.5,"exit":.5,"min_on_tiles":1}:
        raise ValueError("Invalid H7 batch or fixed comparator")
    if len({r["id"] for r in c["rules"]})!=len(c["rules"]) or len(c["rules"])>8:
        raise ValueError("Invalid rule grid")
    for r in c["rules"]:
        decode_states([],r)
    if len(c["h6_metrics_sha256"])!=64:
        raise ValueError("Expected frozen H6 metrics hash")


class FrozenRhythm:
    def __init__(self, run_dir, metrics, baseline, device, batch_size):
        import torch
        from ..models.rhythm import RhythmNet
        self.torch=torch; self.device=torch.device(device)
        self.batch_size=batch_size; self.baseline=baseline
        self.models={}
        for head in ("waveform","fusion"):
            checkpoint=torch.load(Path(run_dir)/f"best_{head}.pt",map_location="cpu",weights_only=True)
            if (checkpoint["identity"]!=metrics["identity"] or checkpoint["head"]!=head or
                checkpoint["epoch"]!=metrics["best_epochs"][head] or checkpoint["rr_scaler"]!=baseline):
                raise ValueError("Frozen H6 checkpoint identity mismatch")
            m=RhythmNet(len(RR_NAMES))
            m.load_state_dict(checkpoint["model"],strict=True)
            self.models[head]=m.to(self.device).eval()

    def predict(self,x,rr):
        torch=self.torch
        x=np.asarray(x,dtype=np.float32); rr=np.asarray(rr,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=7500 or rr.shape!=(len(x),9) or not np.isfinite(x).all() or not np.isfinite(rr).all():
            raise ValueError("Invalid frozen H6 inputs")
        scaled=scale_rr(rr,self.baseline)
        out={"rr_logistic":logistic_probabilities(scaled,self.baseline),"waveform":[],"fusion":[]}
        with torch.inference_mode():
            for start in range(0,len(x),self.batch_size):
                sl=slice(start,start+self.batch_size)
                a=torch.from_numpy(x[sl,None,:]).to(self.device)
                b=torch.from_numpy(scaled[sl]).to(self.device)
                for i,head in enumerate(("waveform","fusion")):
                    logits=self.models[head](a,b)[i]
                    out[head].extend(logits.softmax(dim=1)[:,1].cpu().tolist())
        return {h:np.asarray(v,dtype=float) for h,v in out.items()}


def reproduce(model,x,rr,idx,pred):
    """Actual H6 checkpoint inference, all validation/test windows, no refitting."""
    out={}
    for split in ("validation","test"):
        rows=[r for r in pred if r["split"]==split]
        p=model.predict(x[idx[split]],rr[idx[split]])
        out[split]={}
        for h in METHODS:
            target=np.array([r["afib_probability"][h] for r in rows])
            if p[h].shape!=target.shape or not np.isfinite(p[h]).all():
                raise ValueError("Frozen prediction shape/finiteness mismatch")
            diff=float(np.max(abs(p[h]-target)))
            mismatch=int(np.count_nonzero((p[h]>=.5)!=(target>=.5)))
            out[split][h]={"max_abs_difference":diff,"threshold_decision_mismatches":mismatch,"windows":len(target)}
            if diff>1e-4 or mismatch:
                raise ValueError(f"Frozen H6 inference mismatch {split} {h}: {diff} {mismatch}")
    return out


def infer_excerpt(signal,start,fs,window,hop,model,detector=None):
    """No reference labels in inference path. Every window is represented."""
    signal=np.asarray(signal,dtype=np.float32)
    end=start+len(signal)
    starts=window_starts(start,end,window,hop)
    windows=[]; xs=[]; rrs=[]; indices=[]
    for pos in starts:
        x=signal[pos-start:pos-start+window]
        reason=bad_signal(x,fs)
        row={"start_sample":pos,"end_sample":pos+window,"signal_status":reason or "finite_nonflat",
             "rr_status":"signal_unavailable","rr_features":None,
             "afib_probability":{h:None for h in METHODS}}
        if not reason:
            f,status=rr_features(x,fs) if detector is None else rr_features(x,fs,detector)
            row["rr_status"]=status
            row["rr_features"]=f.tolist()
            indices.append(len(windows));xs.append(x);rrs.append(f)
        windows.append(row)
    if xs:
        p=model.predict(np.stack(xs),np.stack(rrs))
        if set(p)!=set(METHODS) or any(np.asarray(v).shape!=(len(xs),) or not np.isfinite(v).all() or np.any((v<0)|(v>1)) for v in p.values()):
            raise ValueError("Invalid frozen classifier output")
        for i,k in enumerate(indices):
            for h in METHODS:
                # Explicit H7 conservative abstention, unlike missing-RR placeholder in H6.
                if h=="waveform" or windows[k]["rr_status"]=="valid":
                    windows[k]["afib_probability"][h]=float(p[h][i])
    return windows,fuse_tiles(windows,start,end,window,hop)


def evaluate_item(item,method,rule,iou):
    tiles=item["tiles"]
    states=decode_states([r["afib_probability"][method] for r in tiles],rule)
    detail=score_excerpt(tiles,states,item["reference_intervals"],iou)
    detail["states"]=states
    # Candidate IDs are scoped to record / excerpt / method / rule / native start.
    for e in detail["candidate_events"]:
        e["candidate_id"]=f'{item["record_id"]}:{item["excerpt_index"]}:{method}:{rule["id"]}:{e["start_sample"]}'
    return detail


def grouped_report(details,fs):
    groups=defaultdict(list)
    for item,detail in details:groups[item["record_id"]].append(detail)
    return {"aggregate":aggregate([d for _,d in details],fs),"per_record":{r:aggregate(v,fs) for r,v in groups.items()},
            "per_excerpt":{f'{i["record_id"]}:{i["excerpt_index"]}':aggregate([d],fs) for i,d in details}}


def run_pilot(c,h6_config,dataset_dir,h6_run_dir,run_dir,device="cuda",resume=False,wfdb_module=None):
    import torch
    import sklearn
    if wfdb_module is None:import wfdb as wfdb_module
    validate_config(c)
    if not (device=="cpu" or device=="cuda" and torch.cuda.is_available()):
        raise ValueError("Requested device unavailable")
    if device=="cuda":os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    x,rr,y,idx,m,metrics,baseline,pred,audit=audit_h6(h6_config,dataset_dir,h6_run_dir,c["h6_metrics_sha256"])
    if audit["h6_git_commit"]!=c["h6_git_commit"]:
        raise ValueError("Not the frozen H6 revision")
    model=FrozenRhythm(h6_run_dir,metrics,baseline,device,c["batch_size"])
    audit["neural_checkpoint_reproduction"]=reproduce(model,x,rr,idx,pred)
    del x,rr,y,pred
    run_dir=Path(run_dir)
    identity={"git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             "config":c,"h6_audit":audit,"record_groups":{s:h6_config["split_groups"][s] for s in ("validation","test")},
             "versions":{"python":platform.python_version(),"torch":str(torch.__version__),"numpy":np.__version__,
                         "wfdb":wfdb_module.__version__,"sklearn":sklearn.__version__,"cuda":torch.version.cuda},
             "gpu":torch.cuda.get_device_name(0) if device=="cuda" else None,"device":device}
    state={"status":"running","identity":identity,"started_utc":now(),"inference_sha256":{}}
    mp=run_dir/"run_manifest.json"
    if resume:
        existing=read_json(mp)
        if existing["identity"]!=identity or existing["status"]=="complete":
            raise ValueError("H7 resume identity mismatch or already complete")
        state=existing;state["status"]="running";state.pop("error",None)
    else:run_dir.mkdir(parents=True,exist_ok=False)
    write_json(mp,state)
    fs=h6_config["sampling_rate_hz"];window=fs*c["window_seconds"];hop=fs*c["hop_seconds"]
    rules=c["rules"]; selections={};reports={}
    try:
        for split in ("validation","test"):
            items=[]
            # Only the validation pass can choose rule parameters. Test is read after selection saved.
            for rid in h6_config["split_groups"][split]:
                rec=m["records"][rid]
                hdr=wfdb_module.rdheader(rid,pn_dir=h6_config["pn_dir"])
                ann=wfdb_module.rdann(rid,"atr",pn_dir=h6_config["pn_dir"])
                intervals=rhythm_intervals(ann.sample,ann.symbol,ann.aux_note,hdr.sig_len)
                if (hdr.fs!=fs or hdr.sig_len!=rec["length"] or hdr.sig_name[0]!=rec["source_lead"] or
                    hdr.units[0]!=rec["source_unit"] or [list(v) for v in intervals]!=rec["intervals"]):
                    raise ValueError(f"{rid}: source no longer matches frozen H6")
                for i,(start,end) in enumerate(excerpt_ranges(hdr.sig_len,fs,c["excerpt_seconds"],c["hop_seconds"])):
                    name=f"inference_{split}_{rid}_{i}.json";path=run_dir/name
                    if name in state["inference_sha256"]:
                        if sha256(path)!=state["inference_sha256"][name]:
                            raise ValueError("H7 partial inference hash mismatch")
                        item=read_json(path)
                        if (item["record_id"],item["split"],item["excerpt_index"],item["start_sample"],item["end_sample"])!=(rid,split,i,start,end):
                            raise ValueError("H7 partial inference identity mismatch")
                    else:
                        raw=wfdb_module.rdrecord(rid,pn_dir=h6_config["pn_dir"],sampfrom=start,sampto=end,channels=[0],physical=True)
                        if raw.fs!=fs or raw.sig_name[0]!=rec["source_lead"] or raw.units[0]!=rec["source_unit"]:
                            raise ValueError("Source lead/rate/unit inconsistent")
                        signal=to_mv(raw.p_signal[:,0],raw.units[0])
                        if signal.shape!=(end-start,):raise ValueError("Unexpected excerpt length")
                        windows,tiles=infer_excerpt(signal,start,fs,window,hop,model)
                        item={"record_id":rid,"split":split,"excerpt_index":i,"start_sample":start,"end_sample":end,
                              "source_fs_hz":fs,"source_lead":rec["source_lead"],"source_unit":rec["source_unit"],
                              "windows":windows,"tiles":tiles,"reference_intervals":clipped_reference(intervals,start,end)}
                        write_json(path,item);state["inference_sha256"][name]=sha256(path)
                        write_json(mp,state)
                        print(split,rid,i,"windows",len(windows),"tiles",len(tiles),flush=True)
                    # Verify readback grid and reference even after resume; use reference for scoring only.
                    if fuse_tiles(item["windows"],start,end,window,hop)!=item["tiles"] or [list(v) for v in clipped_reference(intervals,start,end)]!=[list(v) for v in item["reference_intervals"]]:
                        raise ValueError("Inference tile/reference mismatch")
                    items.append(item)
            if split=="validation":
                grid={}
                for method in METHODS:
                    grid[method]={}
                    for rule in rules:
                        details=[evaluate_item(item,method,rule,c["event_iou"]) for item in items]
                        grid[method][rule["id"]]=aggregate(details,fs)
                    selections[method]=select_rule(grid[method],rules)
                frozen={"selection":"max validation AF time F1 incl unavailable, then event F1, then config order",
                        "rules":selections,"validation_grid":grid}
                sp=run_dir/"selection.json"
                if sp.exists() and read_json(sp)!=frozen:
                    raise ValueError("Previously saved H7 validation selection differs")
                write_json(sp,frozen)
                print("Frozen validation rules",selections,flush=True)
            reports[split]={}
            for method in METHODS:
                reports[split][method]={}
                for mode,rule in (("fixed",rules[0]),("selected",selections[method])):
                    details=[]
                    for item in items:
                        d=evaluate_item(item,method,rule,c["event_iou"])
                        details.append((item,d))
                    reports[split][method][mode]=grouped_report(details,fs)
                    # Full event details preserve native excerpt IDs, matches, and evidence indices.
                    write_json(run_dir/f"events_{split}_{method}_{mode}.json",
                               [{"record_id":item["record_id"],"excerpt_index":item["excerpt_index"],
                                 "start_sample":item["start_sample"],"end_sample":item["end_sample"],
                                 "source_fs_hz":fs,"source_lead":item["source_lead"],"rule":rule,**d} for item,d in details])
        expected=len(identity["record_groups"]["validation"]+identity["record_groups"]["test"])*3
        if len(state["inference_sha256"])!=expected:
            raise ValueError("Unexpected excerpt inventory")
        result={"status":"complete","identity":identity,"selected_rules":selections,"reports":reports,
                "artifact_sha256":{**state["inference_sha256"],**{p.name:sha256(p) for p in run_dir.glob("events_*.json")},
                                   "selection.json":sha256(run_dir/"selection.json")},
                "limitations":["H6-exposed record groups: not independent external test",
                   "3 x 1 h excerpts per record, no full-record AF burden; source N is not sinus",
                   "coordinate grid 15 s; offline averaging/backdating; candidates only, no clinical event confirmation",
                   "AFL/J/unknown scored separately, no AF/non-AF labels forced",
                   "flat/nonfinite check only; H1 not accepted; RR-dependent methods abstain for unavailable RR"]}
        write_json(run_dir/"metrics.json",result)
        state.update(status="complete",completed_utc=now(),metrics_sha256=sha256(run_dir/"metrics.json"))
        write_json(mp,state)
        return result
    except Exception as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        write_json(mp,state)
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True);p.add_argument("--h6-config",required=True)
    p.add_argument("--dataset-dir",required=True);p.add_argument("--h6-run-dir",required=True);p.add_argument("--run-dir",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    run_pilot(read_json(a.config),read_json(a.h6_config),a.dataset_dir,a.h6_run_dir,a.run_dir,a.device,a.resume)


if __name__=="__main__":
    main()
