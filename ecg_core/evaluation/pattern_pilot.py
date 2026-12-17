"""H8 fixed state-machine pilot on audited H2/H4 artifacts, no model fitting."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.evaluation.h4_audit import audit_h4,read_json,HELD_OUT
from ecg_core.evaluation.qrs_pilot import score_record,valid_segments
from ecg_core.evaluation.patterns import (validate_config,make_stream,detect_patterns,match_pattern_events,
    score_events,summarize,inventory,KINDS,SCORES)

METHODS=("oracle_logistic","oracle_neural","xqrs_h4","neural_h4")


def now():return datetime.now(timezone.utc).isoformat()


def annotation_map(a):
    return {int(p):(str(c),None) for p,c in zip(a["ref"],a["labels"])}


def prediction_map(rows):
    vals={}
    for row in rows:
        p=int(row["source_sample"])
        if p in vals:raise ValueError("Duplicate frozen observation")
        vals[p]=(row["predicted_class"],float(max(row["class_probabilities"])))
    return vals


def reference_part(a,meta,cfg):
    rows=make_stream(a["ref"],a["valid"],annotation_map(a))
    events=detect_patterns(rows,a["valid"],cfg)
    for e in events:e["reference_id"]=f'{meta["record_id"]}:reference:{e["kind"]}:{e["start_sample"]}'
    return rows,events


def method_inputs(audit,h2_pos,cascade,rid,split,method):
    a,meta=audit["records"][rid]
    if method.startswith("oracle_"):
        key="baseline" if method=="oracle_logistic" else "neural"
        rows=[r for r in audit["oracle"][split][key] if r["record_id"]==rid]
        return a["ref"],prediction_map(rows)
    detector="xqrs" if method=="xqrs_h4" else "neural"
    return np.asarray(h2_pos[split][detector][rid],dtype=np.int64),prediction_map(cascade[detector][split][rid])


def evaluate_record(a,meta,reference,positions,classes,method,gate,threshold,cfg):
    rows=make_stream(positions,a["valid"],classes,threshold)
    events=detect_patterns(rows,a["valid"],cfg)
    rid=meta["record_id"]
    for r in rows:r["beat_id"]=f'{rid}:{method}:{r["source_sample"]}'
    for e in events:
        e["candidate_id"]=f'{rid}:{method}:{gate}:{e["kind"]}:{e["start_sample"]}'
        e["member_beat_ids"]=[f"{rid}:{method}:{s}" for s in e["member_samples"]]
        e["ectopic_beat_ids"]=[f"{rid}:{method}:{s}" for s in e["ectopic_samples"]]
    match=score_record(a["ref"],positions,a["valid"],cfg["matching_tolerance_ms"])
    mapping={p:r for r,p in match.pairs}
    all_targets={r["source_sample"] for r in reference[0] if r["pattern_state"] is not None}
    matched_usable={mapping[r["source_sample"]] for r in rows if r["pattern_state"] is not None and r["source_sample"] in mapping}
    coverage={"location_tp":len(match.pairs),"location_fp":len(match.false_detections),"location_fn":len(match.misses),
              "usable_reference_centers":len(all_targets),"matched_pattern_usable_reference_centers":len(matched_usable&all_targets),
              **inventory(rows)}
    result={"record_id":rid,"patient_group":meta["patient_group"],"split":meta["split"],"lead":meta["lead"],
            "source_fs_hz":cfg["source_fs_hz"],"method":method,"gate":gate,"threshold":threshold,
            "coverage":coverage,"observations":rows,"candidate_events":events,
            "reference_event_count":len(reference[1]),"scores":{}}
    # Reference mapping is used only after candidates are emitted.
    for score_mode in SCORES:
        matches=match_pattern_events(reference[1],events,mapping,score_mode,cfg["anchor_jaccard_threshold"])
        result["scores"][score_mode]={"matches":matches,"counts":score_events(reference[1],events,matches)}
    return result


def group_report(details):
    groups=defaultdict(list)
    for d in details:groups[d["patient_group"]].append(d)
    cov=Counter()
    availability=Counter();class_counts=Counter()
    for d in details:
        c=d["coverage"]
        cov.update({k:v for k,v in c.items() if k not in ("availability","usable_by_class")})
        availability.update(c["availability"]);class_counts.update(c["usable_by_class"])
    coverage={**dict(cov),"availability":dict(sorted(availability.items())),"usable_by_class":dict(sorted(class_counts.items())),
              "usable_observation_fraction":cov["usable_centers"]/cov["centers"] if cov["centers"] else None,
              "reference_usable_coverage":cov["matched_pattern_usable_reference_centers"]/cov["usable_reference_centers"] if cov["usable_reference_centers"] else None}
    reports={"coverage":coverage}
    for score in SCORES:
        summ=lambda ds:summarize([d["scores"][score]["counts"] for d in ds])
        reports[score]={"overall":summ(details),"per_record":{d["record_id"]:summ([d]) for d in details},
                        "per_patient_group":{k:summ(v) for k,v in sorted(groups.items())}}
    return reports


def run(cfg,data_dir,h2_dir,h4_dir,out,commit):
    validate_config(cfg);out=Path(out);data_dir,h2_dir,h4_dir=map(Path,(data_dir,h2_dir,h4_dir))
    if out.exists():raise FileExistsError("Do not overwrite H8 run")
    if hash_file(h4_dir/"metrics.json")!=cfg["h4_metrics_sha256"]:
        raise ValueError("Wrong H4 frozen run")
    audit=audit_h4(data_dir,h2_dir,h4_dir)
    h2_pos=read_json(h2_dir/"predictions.json");cascade=read_json(h4_dir/"cascade_predictions.json")
    identity={"schema_version":cfg["schema_version"],"purpose":cfg["purpose"],"config":cfg,"git_commit":commit,
        "packages":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
        "dataset_manifest_sha256":audit["metrics"]["dataset_manifest_sha256"],
        "dataset_data_sha256":audit["metrics"]["dataset_data_sha256"],"split_sha256":audit["metrics"]["split_sha256"],
        "h4_git_commit":audit["metrics"]["git_commit"],"h4_best_epoch":audit["metrics"]["best_epoch"],
        "h4_artifact_sha256":audit["digests"],"frozen_h2":audit["metrics"]["frozen_h2"],
        "reference_scope":"coarse_annotation_derived_pattern_proxy","auto_confirm_allowed":False}
    out.mkdir(parents=True,exist_ok=False)
    state={**identity,"status":"running","started_utc":now()}
    write_json(out/"run_manifest.json",state)
    try:
        refs={};ref_reports={};reports={}
        for split in ("train",*HELD_OUT):
            data=[];counts=Counter()
            for rid,(a,meta) in audit["records"].items():
                if meta["split"]!=split:continue
                rows,ev=reference_part(a,meta,cfg);refs[rid]=(rows,ev)
                for r in rows:r["beat_id"]=f'{rid}:reference:{r["source_sample"]}'
                for e in ev:
                    e["member_beat_ids"]=[f'{rid}:reference:{s}' for s in e["member_samples"]]
                    e["ectopic_beat_ids"]=[f'{rid}:reference:{s}' for s in e["ectopic_samples"]]
                data.append({"record_id":rid,"patient_group":meta["patient_group"],"split":split,"lead":meta["lead"],
                         "source_fs_hz":cfg["source_fs_hz"],"source_start":meta["source_start"],"source_end_exclusive":meta["source_end_exclusive"],
                         "source_valid_intervals":[[int(s),int(e)] for s,e in valid_segments(a["valid"])],
                         "observations":rows,"reference_events":ev,"coverage":inventory(rows)})
                counts.update(e["kind"] for e in ev)
            ref_reports[split]={"pattern_counts":{k:counts[k] for k in KINDS},"records":len(data),
                                "reference_events":sum(counts.values()),"records_with_events":sum(bool(x["reference_events"]) for x in data)}
            write_json(out/f"reference_{split}.json",data)
            print("Reference",split,ref_reports[split],flush=True)
        for split in HELD_OUT:
            reports[split]={}
            for method in METHODS:
                reports[split][method]={}
                for gate,threshold in cfg["gates"].items():
                    details=[]
                    for rid,(a,meta) in audit["records"].items():
                        if meta["split"]!=split:continue
                        pos,classes=method_inputs(audit,h2_pos,cascade,rid,split,method)
                        d=evaluate_record(a,meta,refs[rid],pos,classes,method,gate,threshold,cfg)
                        details.append(d)
                    report=group_report(details)
                    reports[split][method][gate]=report
                    write_json(out/f"patterns_{split}_{method}_{gate}.json",details)
                    print(split,method,gate,"exact",report["exact_evidence"]["overall"]["micro"],
                          "overlap",report["anchor_overlap"]["overall"]["micro"],flush=True)
        files=sorted(list(out.glob("reference_*.json"))+list(out.glob("patterns_*.json")))
        if len(files)!=19:raise ValueError("H8 output artifact inventory mismatch")
        result={**identity,"status":"complete","reference_reports":ref_reports,"reports":reports,
                "artifact_sha256":{p.name:hash_file(p) for p in files},
                "limitations":["Reference patterns are deterministic proxies from coarse labels, not reviewed rhythm episodes",
                   "N is not sinus; S/V include heterogeneous ectopic/escape classes, not confirmed PAC/PVC",
                   "Observed pair/triplet/run and periodic chains are candidate patterns, not VT/SVT diagnoses",
                   "H2 source annotation mask is a retrospective evaluation scope, not learned signal quality",
                   "Missed undetected beats may change apparent adjacency; no reference correction at inference",
                   "H2/H4 exposed holdout, limited 5-minute per-record scope; no external or clinical validation",
                   "Argmax and 0.7 fixed score gate are descriptive; scores uncalibrated, no test tuning"]}
        write_json(out/"metrics.json",result)
        state.update(status="complete",completed_utc=now(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state)
        return result
    except Exception as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        write_json(out/"run_manifest.json",state)
        raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","dataset-dir","h2-run-dir","h4-run-dir","run-dir"):p.add_argument("--"+k,required=True)
    a=p.parse_args()
    run(read_json(a.config),a.dataset_dir,a.h2_run_dir,a.h4_run_dir,a.run_dir,
        subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())

if __name__=="__main__":main()
