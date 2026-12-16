"""H5 first morphology template experiment, frozen H4 and H2 inputs only."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.evaluation.h4_audit import audit_h4, read_json, DETECTORS, HELD_OUT
from ecg_core.evaluation.qrs_pilot import score_record
from ecg_core.evaluation.template import aggregate_records, record_metrics
from ecg_core.templates.cluster import cluster_record, validate_config, METHODS
from ecg_core.training.quality import clean_revision, runtime_versions
from ecg_core.training.beat import infer


def iter_oracle(audit, split):
    x,_,y,rows=audit["parts"][split];e=audit["embeddings"][split]
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault(r["record_id"],[]).append(i)
    for rid,inds in groups.items():
        idx=np.asarray(inds,dtype=np.int64)
        yield rid,x[idx],e[idx],[rows[i] for i in idx],[BEAT_CLASSES[i] for i in y[idx]]


def select_thresholds(audit, cfg):
    """Only the original train records enter this parameter selection."""
    train=list(iter_oracle(audit,"train"))
    if not train or any(r["split"]!="train" for _,_,_,rows,_ in train for r in rows):
        raise ValueError("Train-only threshold selection violated")
    candidates={};selected={}
    for method in METHODS:
        values=[]
        for similarity in cfg["similarity_grid"][method]:
            scores=[]
            for rid,x,e,rows,ref in train:
                labels,_,mask=cluster_record(x,e,rows,method,similarity,cfg,materialize=False)
                scores.append(record_metrics(labels,ref,mask,cfg["minimum_repeated_template_size"]))
            totals=aggregate_records(scores)
            # Disclose every candidate. Pair F1 penalizes both splitting and
            # joining different coarse reference classes; ties choose higher similarity.
            values.append({"min_similarity":similarity,
                           **{k:totals[k] for k in ("reference_pair_f1","record_mean_reference_pair_f1",
                               "reference_majority_purity","review_unit_compression_upper_bound","review_units")}})
        if any(v["record_mean_reference_pair_f1"] is None for v in values):
            raise ValueError("No scored training reference pairs")
        candidates[method]=values
        selected[method]=max(values,key=lambda v:(v["record_mean_reference_pair_f1"],v["min_similarity"]))["min_similarity"]
    return selected,candidates


def load_frozen_model(audit,h4_dir,device_name):
    import torch
    from ecg_core.models.beat import H4BeatNet
    if device_name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose GPU or explicitly use CPU")
    device=torch.device(device_name)
    p=Path(h4_dir)/"best_model.pt"
    saved=torch.load(p,map_location="cpu",weights_only=True)
    metrics=audit["metrics"];ident=saved["identity"]
    for k in ("git_commit","dataset_manifest_sha256","dataset_data_sha256","split_sha256","config",
              "model_version","classes","active_train_classes","frozen_h2"):
        if ident[k]!=metrics[k]:
            raise ValueError(f"H4 checkpoint identity mismatch: {k}")
    if saved["best_epoch"]!=metrics["best_epoch"] or saved["active_train_classes"]!=metrics["active_train_classes"]:
        raise ValueError("H4 checkpoint epoch/class mismatch")
    t=metrics["config"]["training"]
    model=H4BeatNet(t["channels"],t["embedding_dim"]).to(device)
    model.load_state_dict(saved["state_dict"],strict=True)
    active=torch.as_tensor(audit["active"],dtype=torch.bool,device=device)
    # Deterministic train-only probe connects archived embeddings to weights.
    x,rr,_,_=audit["parts"]["train"]
    inds=np.linspace(0,len(x)-1,min(256,len(x)),dtype=int)
    _,probe=infer(torch,model,x[inds],rr[inds],active,t["batch_size"],device)
    expected=audit["embeddings"]["train"][inds]
    if not np.allclose(probe,expected,atol=5e-4,rtol=3e-3):
        raise ValueError("H4 checkpoint does not reproduce archived embedding probe")
    return torch, model, active, device, {"sha256":hash_file(p),"train_probe_count":len(probe),
        "probe_max_absolute_difference":float(np.max(np.abs(probe-expected)))}


def evaluate_group(rid,x,e,rows,ref,method,threshold,cfg,center_source):
    assignment,templates,valid=cluster_record(x,e,rows,method,threshold,cfg)
    score=record_metrics(assignment,ref,valid,cfg["minimum_repeated_template_size"])
    if len(templates)!=score["review_units"]:
        raise RuntimeError("H5 template inventory mismatch")
    for diag,temp in zip(score["clusters"],templates):
        temp["template_id"]=center_source+":"+temp["template_id"]
        temp["center_source"]=center_source
        diag["template_id"]=temp["template_id"]
        if diag["member_count"]!=temp["member_count"]:
            raise RuntimeError("H5 template member count mismatch")
    return score,templates


def oracle_eval(audit,split,cfg,selected):
    reports={};templates={}
    # Clusters are inference-local within a single recording. No global
    # artifact is fitted to validation/test features and no labels enter grouping.
    data=list(iter_oracle(audit,split))
    for method in METHODS:
        scores={};units=[]
        for rid,x,e,rows,ref in data:
            scores[rid],t=evaluate_group(rid,x,e,rows,ref,method,selected[method],cfg,"oracle")
            units.extend(t)
        reports[method]={"overall":aggregate_records(list(scores.values())),"records":scores}
        templates[method]=units
    return reports,templates


def detected_eval(audit,detector,split,cfg,selected,torch,model,active,device):
    reports={m:{} for m in METHODS};templates={m:[] for m in METHODS}
    max_diff=0.;argmax_differences=0;loc={"tp":0,"fp":0,"fn":0}
    batch=audit["metrics"]["config"]["training"]["batch_size"]
    for rid,(x,rr,rows,p) in audit["detected"][(detector,split)].items():
        # Re-encode detected centers and their own RR with frozen H4.
        predicted,e=infer(torch,model,x,rr,active,batch,device)
        if not np.allclose(predicted,p,atol=5e-4,rtol=3e-3):
            raise ValueError("Frozen H4 detected inference differs from saved probabilities")
        if len(p):
            max_diff=max(max_diff,float(np.max(np.abs(predicted-p))))
            argmax_differences+=int(np.sum(predicted.argmax(axis=1)!=p.argmax(axis=1)))
        a,_=audit["records"][rid];src=np.array([r["source_sample"] for r in rows],dtype=np.int64)
        # Reference matching is assessment only; do not use it to cluster or relabel.
        matched=score_record(a["ref"],src,a["valid"],cfg["matching_tolerance_ms"])
        truth={int(s):str(c) for s,c in zip(a["ref"],a["labels"])}
        mapping={p:truth[r] for r,p in matched.pairs}
        ref=[mapping.get(int(s)) for s in src]
        coverage={"tp":len(matched.pairs),"fp":len(matched.false_detections),"fn":len(matched.misses)}
        for k,v in coverage.items():loc[k]+=v
        for method in METHODS:
            score,units=evaluate_group(rid,x,e,rows,ref,method,selected[method],cfg,detector)
            if score["matched_reference_beats"]!=coverage["tp"] or score["unmatched_detections"]!=coverage["fp"]:
                raise RuntimeError("H5 detected observation accounting mismatch")
            reports[method][rid]={**score,"location":coverage}
            templates[method].extend(units)
    prior=audit["metrics"]["cascade"][detector][split]["overall"]
    if any(loc[k]!=prior["location_"+k] for k in loc):raise ValueError("H5 frozen H2 counts changed")
    return {method:{"overall":aggregate_records(list(scores.values())),
                    "location":loc,"records":scores} for method,scores in reports.items()},templates, {
                    "max_absolute_probability_difference":max_diff,"argmax_differences":argmax_differences}


def run(cfg,data_dir,h2_dir,h4_dir,out,commit,device="cuda"):
    validate_config(cfg);out=Path(out)
    if out.exists():raise FileExistsError("Do not overwrite an existing H5 experiment")
    audit=audit_h4(data_dir,h2_dir,h4_dir)
    selected,candidates=select_thresholds(audit,cfg)
    print("H5 train-only selected thresholds",selected,flush=True)
    torch,model,active,dev,checkpoint=load_frozen_model(audit,h4_dir,device)
    provenance={"schema_version":"1.0","purpose":cfg["purpose"],"git_commit":commit,
        "config":cfg,"created_utc":datetime.now(timezone.utc).isoformat(),
        "packages":runtime_versions(),"device":str(dev),"gpu":torch.cuda.get_device_name(0) if dev.type=="cuda" else None,
        "dataset_manifest_sha256":audit["metrics"]["dataset_manifest_sha256"],
        "dataset_data_sha256":audit["metrics"]["dataset_data_sha256"],
        "split_sha256":audit["metrics"]["split_sha256"],"h4_git_commit":audit["metrics"]["git_commit"],
        "h4_best_epoch":audit["metrics"]["best_epoch"],"h4_artifact_sha256":audit["digests"],
        "frozen_h2":audit["metrics"]["frozen_h2"],"h4_checkpoint":checkpoint,
        "selected_min_similarity":selected,"selection_candidates":candidates,"auto_relabel_allowed":False}
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"run_manifest.json",{**provenance,"status":"running"})
    try:
        reports={"oracle":{},"detected":{}};reproduction={}
        for split in ("train",*HELD_OUT):
            report,templates=oracle_eval(audit,split,cfg,selected)
            reports["oracle"][split]=report
            write_json(out/f"templates_oracle_{split}.json",templates)
            print("Oracle",split,{m:report[m]["overall"]["reference_pair_f1"] for m in METHODS},flush=True)
        for detector in DETECTORS:
            reports["detected"][detector]={};reproduction[detector]={}
            for split in HELD_OUT:
                report,templates,fidelity=detected_eval(audit,detector,split,cfg,selected,torch,model,active,dev)
                reports["detected"][detector][split]=report;reproduction[detector][split]=fidelity
                write_json(out/f"templates_{detector}_{split}.json",templates)
                print("Detected",detector,split,{m:report[m]["overall"]["reference_pair_f1"] for m in METHODS},flush=True)
        report={**provenance,"status":"passed","reports":reports,"checkpoint_detected_reproduction":reproduction,
                "template_file_sha256":{p.name:hash_file(p) for p in sorted(out.glob("templates_*.json"))},
                "limitations":["Coarse reference-class purity and pair scores are proxies, not morphology ground truth",
                    "No H4 class/RR features enter grouping, and no template automatically changes a class",
                    "Within-record retrospective inference; one source lead and first 300s; not 24-hour scalable",
                    "Reference masks define research score scope, not available clinical quality labels",
                    "Detected scores separate unmatched detections and missed references; pair scores on matched references only",
                    "Review-unit compression is only a theoretical workload upper bound, not measured review time",
                    "H2/H4 holdout already reviewed; no independent external validation"]}
        write_json(out/"metrics.json",report)
        write_json(out/"run_manifest.json",{**provenance,"status":"passed","completed_utc":datetime.now(timezone.utc).isoformat()})
        print("M2_H5_READY_FOR_REVIEW",out/"metrics.json",flush=True)
        return report
    except Exception as exc:
        write_json(out/"last_error.json",{"status":"failed","error":f"{type(exc).__name__}: {exc}"})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","dataset-dir","h2-run-dir","h4-run-dir","run-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    run(read_json(a.config),a.dataset_dir,a.h2_run_dir,a.h4_run_dir,a.run_dir,clean_revision(),a.device)


if __name__=="__main__":main()
