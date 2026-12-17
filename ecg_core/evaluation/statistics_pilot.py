"""M4 H10: audit frozen H9 and export deterministic, review-only statistics."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.evaluation.uncertainty_pilot import (
    audit_archive, h7_review, h8_review, method_report, summarize_events,
    BEAT_METHODS, RHYTHM_METHODS, HELD_OUT, BEAT_CLASSES, read_json,
)
from ecg_core.evaluation.qrs_pilot import score_record
from ecg_core.evaluation.uncertainty import temperature_scale
from ecg_core.evaluation.events import decode_states, candidate_events
from ecg_core.statistics.research import beat_statistics, rhythm_statistics, partition_scope, ratio, POLICY

CASCADE = ("xqrs_h4", "neural_h4")


def require_close(a,b,path="report"):
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        for k in a: require_close(a[k],b[k],path+"."+str(k))
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)): require_close(x,y,path+"."+str(i))
    elif type(a) in (int,float) and type(b) in (int,float):
        if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10): raise ValueError(f"Mismatch {path}")
    elif a!=b:
        raise ValueError(f"Mismatch {path}")


def check_review(row):
    if row["requires_review"] is not True or row["auto_confirm_allowed"] is not False:
        raise ValueError("Non-review-only evidence")


def audit_h9(h7_dir,h8_dir,h9_dir,cfg):
    m=audit_archive(h9_dir,cfg["h9"]["metrics_sha256"],4)
    h9_cfg=m["identity"]["config"]
    h7=audit_archive(h7_dir,h9_cfg["runs"]["h7"]["metrics_sha256"],37)
    h8=audit_archive(h8_dir,h9_cfg["runs"]["h8"]["metrics_sha256"],19)
    if m["identity"]["git_commit"]!=cfg["h9"]["git_commit"] or m["identity"]["auto_confirm_allowed"] is not False:
        raise ValueError("H9 code or purpose mismatch")
    if m["identity"]["h7_artifact_count"]!=37 or m["identity"]["h8_artifact_count"]!=19:
        raise ValueError("Wrong archive lineage")
    if h8["h4_artifact_sha256"]!=m["identity"]["h4_audited_artifacts"]:
        raise ValueError("H8/H9 H4 archive linkage mismatch")
    beats=read_json(h9_dir/"decisions_h4.json");rhythm=read_json(h9_dir/"decisions_h6.json")
    e7=read_json(h9_dir/"event_review_h7.json");e8=read_json(h9_dir/"event_review_h8.json")
    for r in e7+e8: check_review(r)
    refs={s:{r["record_id"]:r for r in read_json(h8_dir/f"reference_{s}.json")} for s in HELD_OUT}
    totals={s:{k:{} for k in BEAT_METHODS} for s in HELD_OUT}
    for s in HELD_OUT:
        for method in BEAT_METHODS:
            rows_by=defaultdict(list)
            for row in beats[s][method]:
                check_review(row);rows_by[row["record_id"]].append(row)
            expected={r["record_id"]:r for r in read_json(h8_dir/f"patterns_{s}_{method}_argmax.json")}
            if set(expected)!=set(refs[s]) or not set(rows_by)<=set(expected):
                raise ValueError("H9/H8 record mismatch")
            for rid,ref in refs[s].items():
                rows=rows_by[rid]; old=expected[rid]["observations"]
                valid=np.zeros(ref["source_end_exclusive"],dtype=bool)
                for a,b in ref["source_valid_intervals"]:valid[a:b]=True
                reference={r["source_sample"]:r["class"] for r in ref["observations"] if valid[r["source_sample"]]}
                position=[r["source_sample"] for r in rows]
                if position!=[r["source_sample"] for r in old] or ref["source_start"]!=0 or ref["source_fs_hz"]!=360:
                    raise ValueError("H9/H8 source coordinates mismatch")
                if position!=sorted(set(position)):raise ValueError("Duplicate center")
                match=score_record(list(reference),position,valid,h9_cfg["matching_tolerance_ms"])
                mapping={int(b):int(a) for a,b in match.pairs}
                totals[s][method][rid]=dict(reference_total=len(reference),location_misses=len(match.misses),
                    location_false_positives=len(match.false_detections),reference_by_class=dict(Counter(reference.values())))
                for r,o in zip(rows,old):
                    p=r["source_sample"];target=mapping.get(p);label=reference.get(target)
                    if (r["beat_id"]!=o["beat_id"] or r["predicted_class"]!=o["class"]
                        or r["in_scope"]!=bool(valid[p]) or r["reference_sample"]!=target or r["reference_class"]!=label
                        or r["correct"]!=(bool(r["available"] and label is not None and label==r["predicted_class"]) if valid[p] else None)):
                        raise ValueError("H9 reference or observed identity mismatch")
                    require_close(r["raw_confidence"],o["score"],"H8 raw score")
    for head,rows,classes,active,tot in (("beat",beats,list(BEAT_CLASSES),np.ones(6,dtype=bool),totals),
                                         ("rhythm",rhythm,[0,1],np.ones(2,dtype=bool),None)):
        temps={k:v["temperature"] for k,v in m[head].items()}
        for s in HELD_OUT:
            for method,t in temps.items():
                sr=rows[s][method]
                for r in sr:check_review(r)
                available=[r for r in sr if r["available"]]
                if available:
                    p=np.asarray([r["raw_probability"] for r in available])
                    q=temperature_scale(p,t,active)
                    for r,val in zip(available,q):
                        require_close(r["confidence"],float(val[classes.index(r["predicted_class"])]),"scaled score")
        before=[r["policies"].copy() for s in HELD_OUT for method in temps for r in rows[s][method]]
        report=method_report(rows,temps,active,h9_cfg,classes,tot)
        after=[r["policies"] for s in HELD_OUT for method in temps for r in rows[s][method]]
        if before!=after: raise ValueError("H9 decision policy reconstruction mismatch")
        require_close(report,m[head],head)
    if h7_review(h7_dir)!=e7 or h8_review(h8_dir,beats)!=e8:
        raise ValueError("H9 event evidence reconstruction mismatch")
    require_close(dict(h7=summarize_events(e7),h8=summarize_events(e8)),m["event_flags"])
    return m,h7,h8,beats,e7,e8,refs


def beat_projection(row):
    # Explicit allowlist: reference class, match, correctness and oracle labels never exported.
    fields=("beat_id","source_sample","predicted_class","in_scope","available","raw_probability",
            "raw_confidence","confidence","alternate_sample","alternate_class","agreement",
            "policies","requires_review","auto_confirm_allowed")
    return {k:row[k] for k in fields}


def base_record(dataset,split,method,rid,group,fs,lead,unit,start,end,excerpt=None):
    return dict(scope_id=f"{dataset}:{split}:{rid}:{method}"+(f":{excerpt}" if excerpt is not None else ""),
        dataset=dataset,split=split,record_id=rid,record_group=group,method=method,excerpt_index=excerpt,
        source_fs_hz=fs,lead=lead,source_unit=unit,start_sample=start,end_sample=end,
        scope="bounded_record_prefix" if dataset=="mitdb" else "bounded_contiguous_excerpt",
        requires_review=True,auto_confirm_allowed=False)


def build_bundle(m,h7,beats,e7,e8,refs,h7_dir,cfg,commit):
    records=[]
    for s in HELD_OUT:
        for method in CASCADE:
            group=defaultdict(list)
            for r in beats[s][method]:group[r["record_id"]].append(r)
            for rid,ref in refs[s].items():
                rows=group[rid]
                units={r["source_unit"] for r in rows}
                if units!={"mV"} or any(r["source_fs_hz"]!=ref["source_fs_hz"] or r["lead"]!=ref["lead"] for r in rows):
                    raise ValueError("Source units/lead mismatch")
                start,end,fs=ref["source_start"],ref["source_end_exclusive"],ref["source_fs_hz"]
                rec=base_record("mitdb",s,method,rid,ref["patient_group"],fs,ref["lead"],"mV",start,end)
                rec["quality_scope_intervals"]=partition_scope(start,end,ref["source_valid_intervals"])
                rec["beats"]=[beat_projection(r) for r in rows]
                rec["rhythm_tiles"]=None
                rec["events"]=[dict(event_id=e["candidate_id"],kind=e["kind"],start_sample=e["start_sample"],
                    end_sample=e["end_sample_exclusive"],member_beat_ids=e["member_beat_ids"],tile_ids=None,
                    onset_censored=e["onset_censored"],offset_censored=e["offset_censored"],
                    review_reasons=e["review_reasons"],requires_review=True,auto_confirm_allowed=False)
                    for e in e8 if (e["split"],e["method"],e["record_id"])==(s,method,rid)]
                rec["task_availability"]=dict(beats="observed_candidate_centers",quality="retrospective_source_scope_only",
                    rhythm="not_synchronized_for_this_scope",delineation="not_implemented",templates="not_integrated",
                    clinical_hrv="not_validated")
                rec["statistics"]=beat_statistics(rec["beats"],rec["events"],ref["source_valid_intervals"],
                    start,end,fs,cfg["rr_min_seconds"],cfg["rr_max_seconds"],cfg["trend_seconds"])
                records.append(rec)
        for method in RHYTHM_METHODS:
            seen=defaultdict(list)
            for d in read_json(h7_dir/f"events_{s}_{method}_selected.json"):
                rid,i=d["record_id"],d["excerpt_index"]
                inf=read_json(h7_dir/f"inference_{s}_{rid}_{i}.json")
                start,end,fs=inf["start_sample"],inf["end_sample"],inf["source_fs_hz"]
                if (start,end,fs)!=(d["start_sample"],d["end_sample"],d["source_fs_hz"]) or d["rule"]!=h7["selected_rules"][method]:
                    raise ValueError("H7 excerpt provenance mismatch")
                if any(max(start,x)<min(end,y) for x,y in seen[rid]):
                    raise ValueError("Overlapping excerpts would double count")
                seen[rid].append((start,end))
                native=inf["tiles"]
                p=[t["afib_probability"][method] for t in native]
                states=decode_states(p,d["rule"])
                if states!=d["states"]:
                    raise ValueError("H7 selected state reconstruction mismatch")
                raw=candidate_events(native,states)
                if len(raw)!=len(d["candidate_events"]) or any(x!={k:y[k] for k in x} for x,y in zip(raw,d["candidate_events"])):
                    raise ValueError("H7 selected event reconstruction mismatch")
                rec=base_record("afdb",s,method,rid,"afdb:"+rid,fs,inf["source_lead"],inf["source_unit"],start,end,i)
                rec["rule"]=d["rule"];rec["quality_scope_intervals"]=None;rec["beats"]=None
                rec["rhythm_tiles"]=[dict(tile_id=f'{rec["scope_id"]}:tile:{j}',start_sample=t["start_sample"],
                    end_sample=t["end_sample"],state={1:"candidate",0:"no_candidate",None:"unavailable"}[v],
                    raw_score=score) for j,(t,v,score) in enumerate(zip(native,states,p))]
                rec["events"]=[]
                for e in e7:
                    if (e["split"],e["method"],e["record_id"],e["excerpt_index"])!=(s,method,rid,i):continue
                    keys=[t["tile_id"] for t in rec["rhythm_tiles"][e["tile_start_index"]:e["tile_end_index_exclusive"]]]
                    rec["events"].append(dict(event_id=e["candidate_id"],kind="AFIB_CANDIDATE",start_sample=e["start_sample"],
                        end_sample=e["end_sample"],member_beat_ids=None,tile_ids=keys,
                        onset_censored=e["onset_censored"],offset_censored=e["offset_censored"],
                        review_reasons=e["review_reasons"],requires_review=True,auto_confirm_allowed=False))
                rec["task_availability"]=dict(beats="not_synchronized_for_this_scope",quality="not_integrated",
                    rhythm="selected_candidate_tiles",delineation="not_implemented",templates="not_integrated",
                    clinical_hrv="not_validated")
                rec["statistics"]=rhythm_statistics(rec["rhythm_tiles"],rec["events"],start,end,fs)
                records.append(rec)
    if len({r["scope_id"] for r in records})!=len(records):
        raise ValueError("Duplicate output scope")
    return dict(schema_version="0.1.0",purpose="research_only_review_candidates",git_commit=commit,
        upstream_runs={**m["identity"]["config"]["runs"],"h9":cfg["h9"]},
        requires_review=True,auto_confirm_allowed=False,records=records)


def aggregate_bundle(bundle):
    """Aggregate native counts within one dataset/split/method only."""
    groups=defaultdict(list)
    for r in bundle["records"]:groups[(r["dataset"],r["split"],r["method"])].append(r)
    totals={}
    for (dataset,split,method),rows in sorted(groups.items()):
        s=[r["statistics"] for r in rows]
        fs={r["source_fs_hz"] for r in rows}
        if len(fs)!=1:raise ValueError("Mixed native sample rates")
        fs=fs.pop()
        total=dict(scopes=len(s),record_groups=len({r["record_group"] for r in rows}),source_fs_hz=fs,
                   observed_scope_seconds=sum(x["source_samples"] for x in s)/fs)
        keys=("observed_centers","class_available","pattern_candidates","pattern_unique_member_beats",
              "pattern_extra_review_flags","source_scope_included_samples","source_scope_excluded_samples") if dataset=="mitdb" else (
              "candidate_samples","no_candidate_samples","unavailable_samples","method_available_samples","event_candidates","extra_review_flags","censored_candidates")
        for k in keys:total[k]=sum(x[k] for x in s)
        if dataset=="mitdb":
            for k in ("state_counts","class_counts","gate_class_counts","pattern_counts"):
                c=Counter()
                for x in s:c.update(x[k])
                total[k]=dict(c)
            total["gate_coverage"]=ratio(total["state_counts"]["passed"],total["observed_centers"]-total["state_counts"]["excluded_scope"])
            for k in ("S","V"):
                total[f"coarse_{k}_fraction_available"]=ratio(total["class_counts"][k],total["class_available"])
                total[f"coarse_{k}_fraction_gated"]=ratio(total["gate_class_counts"][k],total["state_counts"]["passed"])
            for k in ("rr_observed","rr_gated_adjacent"):
                n=sum(x[k]["pair_count"] for x in s);dt=sum(x[k]["rr_sum_samples"] for x in s)
                total[k]=dict(pair_count=n,rr_sum_samples=dt,mean_rate_bpm=60*fs*n/dt if dt else None)
        else:
            for k in ("candidate","no_candidate","unavailable"):
                total[k+"_seconds"]=total[k+"_samples"]/fs
            total["candidate_fraction_available"]=ratio(total["candidate_samples"],total["method_available_samples"])
            total["candidate_fraction_observed"]=ratio(total["candidate_samples"],sum(x["source_samples"] for x in s))
        totals.setdefault(dataset,{}).setdefault(split,{})[method]=total
    return totals


def csv_stats(path,bundle):
    # Typed JSON is canonical. CSV is a purpose-limited flattened review view.
    fields=["scope_id","dataset","split","method","record_id","excerpt_index","metric","value","numerator","denominator","unit"]
    def flatten(name,obj):
        if isinstance(obj,dict):
            if set(obj)=={"numerator","denominator","value"}:
                yield name,obj["value"],obj["numerator"],obj["denominator"],"fraction"
            else:
                for k,v in obj.items(): yield from flatten(name+"."+k if name else k,v)
        elif isinstance(obj,(int,float)) or obj is None:
            unit="bpm" if name.endswith("_bpm") else "ms" if name.endswith("_ms") else "s" if name.endswith("_seconds") else "samples" if name.endswith("_samples") else "count"
            yield name,obj,None,None,unit
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in bundle["records"]:
            for metric,value,n,d,unit in flatten("",r["statistics"]):
                writer.writerow({**{k:r[k] for k in fields[:6]},"metric":metric,"value":value,"numerator":n,"denominator":d,"unit":unit})


def run(cfg,h7_dir,h8_dir,h9_dir,out,schema_path,commit):
    from jsonschema import Draft202012Validator
    h7_dir,h8_dir,h9_dir,out,schema_path=map(Path,(h7_dir,h8_dir,h9_dir,out,schema_path))
    if out.exists():raise FileExistsError("Do not overwrite H10 run")
    if not (0<cfg["rr_min_seconds"]<=cfg["rr_max_seconds"] and type(cfg["trend_seconds"]) is int and cfg["trend_seconds"]>0):
        raise ValueError("Invalid statistic parameters")
    m,h7,_,beats,e7,e8,refs=audit_h9(h7_dir,h8_dir,h9_dir,cfg)
    bundle=build_bundle(m,h7,beats,e7,e8,refs,h7_dir,cfg,commit)
    schema=read_json(schema_path);Draft202012Validator.check_schema(schema);validator=Draft202012Validator(schema)
    validator.validate(bundle)
    identity=dict(config=cfg,git_commit=commit,versions=dict(python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__),schema_sha256=hash_file(schema_path),upstream_runs=bundle["upstream_runs"],
        audit=dict(h9_files=4,h7_files=37,h8_files=19,h9_report_reconstructed=True,h9_event_reviews_reconstructed=True),
        auto_confirm_allowed=False)
    out.mkdir(parents=True)
    state=dict(identity=identity,status="running",started_utc=datetime.now(timezone.utc).isoformat())
    write_json(out/"run_manifest.json",state)
    try:
        write_json(out/"research_bundle.json",bundle)
        persisted=read_json(out/"research_bundle.json");validator.validate(persisted)
        if persisted!=bundle:raise ValueError("JSON round trip differs")
        csv_stats(out/"statistics.csv",persisted)
        result=dict(status="complete",identity=identity,scope_count=len(bundle["records"]),
            summaries=aggregate_bundle(persisted),artifact_sha256={k:hash_file(out/k) for k in ("research_bundle.json","statistics.csv")},
            limitations=["Exposed held-out data; reference scope is not learned quality", "Alternate methods are separate scenarios, not additive",
                "Observed RR pair proxy, not validated clinical HR or NN/HRV","AFDB excerpt candidate fraction is not full-record AF burden",
                "No cross-dataset fusion, clinical finalization, H3 delineation or H5 template integration",
                "Internal JSON schema only, not FHIR/DICOM or a regulatory standard"])
        write_json(out/"metrics.json",result)
        state.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state)
        return result
    except Exception as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}");write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    for k in ("config","h7-run-dir","h8-run-dir","h9-run-dir","run-dir","schema"):p.add_argument("--"+k,required=True)
    a=p.parse_args()
    m=run(read_json(a.config),a.h7_run_dir,a.h8_run_dir,a.h9_run_dir,a.run_dir,a.schema,
          subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    print("Research scopes:",m["scope_count"])
    for dataset,by_split in m["summaries"].items():
        for method,v in by_split["test"].items():print(dataset,method,v)
    print("M4_H10_READY_FOR_REVIEW")
if __name__=="__main__":main()
