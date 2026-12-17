"""H9: frozen-output calibration, selective review, and evidence propagation."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.evaluation.h4_audit import audit_h4, read_json, HELD_OUT, BEAT_CLASSES
from ecg_core.evaluation.h6_audit import audit_h6, METHODS as RHYTHM_METHODS
from ecg_core.evaluation.pattern_pilot import METHODS as BEAT_METHODS
from ecg_core.evaluation.qrs_pilot import score_record
from ecg_core.evaluation.uncertainty import (
    temperature_scale, fit_temperature, calibration_report, risk, select_threshold,
    review_reasons, member_review, tile_review,
)

POLICIES = {"score_only": False, "score_and_agreement": True}


def now():
    return datetime.now(timezone.utc).isoformat()


def audit_archive(directory, expected, count=None):
    directory = Path(directory)
    m = read_json(directory / "metrics.json")
    r = read_json(directory / "run_manifest.json")
    if (hash_file(directory / "metrics.json") != expected or r["metrics_sha256"] != expected
            or m["status"] != "complete" or r["status"] != "complete"):
        raise ValueError("Frozen archive identity mismatch")
    if "identity" in m and m["identity"] != r["identity"]:
        raise ValueError("Archive manifest identity mismatch")
    files = m["artifact_sha256"]
    if count is not None and len(files) != count:
        raise ValueError("Archive inventory mismatch")
    for name, sha in files.items():
        if Path(name).name != name or hash_file(directory / name) != sha:
            raise ValueError(f"Archive hash mismatch: {name}")
    return m


def calibrate(p, y, t, active, decisions=None):
    p = np.asarray(p, dtype=float).reshape(-1, len(active))
    y = np.asarray(y, dtype=int)
    return {"raw": calibration_report(p, y, decisions=decisions),
            "temperature": calibration_report(temperature_scale(p, t, active), y, decisions=decisions)}


def map_predictions(rows):
    return {int(r["source_sample"]): r for r in rows}


def build_beat_rows(audit, positions, cascade, config):
    result = {s: {m: [] for m in BEAT_METHODS} for s in HELD_OUT}
    totals = {s: {m: {} for m in BEAT_METHODS} for s in HELD_OUT}
    active = audit["active"]
    temperatures = {}
    for m, key in (("oracle_logistic", "baseline"), ("oracle_neural", "neural")):
        rows = audit["oracle"]["validation"][key]
        p = [r["class_probabilities"] for r in rows]
        y = [BEAT_CLASSES.index(r["reference_class"]) for r in rows]
        temperatures[m] = fit_temperature(p, y, config["temperature_bounds"], active)
    temperatures.update(xqrs_h4=temperatures["oracle_neural"], neural_h4=temperatures["oracle_neural"])
    for rid, (a, meta) in audit["records"].items():
        s = meta["split"]
        if s not in HELD_OUT:
            continue
        valid = a["valid"]
        refs = {int(p): str(c) for p, c in zip(a["ref"], a["labels"]) if valid[p]}
        pos = {"oracle_logistic": a["ref"], "oracle_neural": a["ref"],
               "xqrs_h4": positions[s]["xqrs"][rid], "neural_h4": positions[s]["neural"][rid]}
        maps = {m: map_predictions([r for r in audit["oracle"][s][key] if r["record_id"] == rid])
                for m, key in (("oracle_logistic", "baseline"), ("oracle_neural", "neural"))}
        maps.update(xqrs_h4=map_predictions(cascade["xqrs"][s][rid]),
                    neural_h4=map_predictions(cascade["neural"][s][rid]))
        det_pairs = score_record(pos["xqrs_h4"], pos["neural_h4"], valid, config["matching_tolerance_ms"]).pairs
        peers = {"xqrs_h4": dict(det_pairs), "neural_h4": {b: a for a, b in det_pairs}}
        peers.update(oracle_logistic={p:p for p in refs}, oracle_neural={p:p for p in refs})
        alt = dict(oracle_logistic="oracle_neural", oracle_neural="oracle_logistic",
                   xqrs_h4="neural_h4", neural_h4="xqrs_h4")
        for m in BEAT_METHODS:
            match = score_record(a["ref"], pos[m], valid, config["matching_tolerance_ms"])
            mapping = {int(b): int(a) for a, b in match.pairs}
            totals[s][m][rid] = {"reference_total": len(refs), "location_misses": len(match.misses),
                                  "location_false_positives": len(match.false_detections),
                                  "reference_by_class": dict(Counter(refs.values()))}
            probabilities = [r["class_probabilities"] for r in maps[m].values()]
            scaled = temperature_scale(np.asarray(probabilities).reshape(-1, len(active)), temperatures[m], active)
            qmap = dict(zip(maps[m], scaled))
            for center in pos[m]:
                p = int(center)
                r = maps[m].get(p)
                in_scope = bool(valid[p])
                available = in_scope and r is not None
                peer_sample = peers[m].get(p)
                peer = maps[alt[m]].get(peer_sample)
                label = r["predicted_class"] if available else None
                peer_label = peer["predicted_class"] if in_scope and peer is not None else None
                ref = mapping.get(p)
                target = refs.get(ref)
                result[s][m].append(dict(
                    record_id=rid, patient_group=meta["patient_group"], split=s,
                    beat_id=f"{rid}:{m}:{p}", source_sample=p, source_fs_hz=meta["source_fs_hz"],
                    lead=meta["lead"], source_unit=meta["source_unit"],
                    in_scope=in_scope, available=available, predicted_class=label,
                    alternate_sample=int(peer_sample) if peer_sample is not None else None,
                    alternate_class=peer_label, agreement=bool(available and peer_label == label),
                    raw_probability=r["class_probabilities"] if available else None,
                    raw_confidence=float(max(r["class_probabilities"])) if available else None,
                    confidence=float(qmap[p][BEAT_CLASSES.index(label)]) if available else None,
                    reference_sample=ref, reference_class=target,
                    correct=bool(available and target is not None and label == target) if in_scope else None,
                    requires_review=True, auto_confirm_allowed=False,
                ))
    return result, totals, temperatures


def build_rhythm_rows(pred, config, records):
    output = {s: {m: [] for m in RHYTHM_METHODS} for s in HELD_OUT}
    temperatures = {}
    for m in RHYTHM_METHODS:
        for s in HELD_OUT:
            rows = [r for r in pred if r["split"] == s]
            score = np.array([r["afib_probability"][m] for r in rows])
            p = np.column_stack([1-score, score])
            labels = np.array([r["label"] for r in rows])
            available = np.array([m == "waveform" or r["rr_status"] == "valid" for r in rows])
            if s == "validation":
                temperatures[m] = fit_temperature(p[available], labels[available], config["temperature_bounds"])
            q = temperature_scale(p, temperatures[m])
            for r, raw, calibrated, use in zip(rows, p, q, available):
                predicted = int(raw[1] >= .5)
                agree = r["rr_status"] == "valid" and len({v >= .5 for v in r["afib_probability"].values()}) == 1
                output[s][m].append(dict(record_id=r["record_id"], patient_group="afdb:"+r["record_id"],
                    split=s, start_sample=r["start_sample"], end_sample=r["end_sample"],
                    source_fs_hz=records[r["record_id"]]["source_fs_hz"],
                    lead=records[r["record_id"]]["source_lead"], source_unit=records[r["record_id"]]["source_unit"], rr_status=r["rr_status"], in_scope=True, available=bool(use),
                    predicted_class=predicted, reference_class=r["label"], raw_probability=raw.tolist(),
                    raw_confidence=float(raw[predicted]) if use else None,
                    confidence=float(calibrated[predicted]) if use else None, agreement=agree,
                    correct=bool(use and predicted == r["label"]), requires_review=True, auto_confirm_allowed=False))
    return output, temperatures


def report_scope(rows, threshold, agreement, totals=None):
    v = risk(rows, threshold, agreement)
    if totals is not None:
        n = sum(x["reference_total"] for x in totals.values())
        v.update(reference_total=n, location_misses=sum(x["location_misses"] for x in totals.values()),
                 location_false_positives=sum(x["location_false_positives"] for x in totals.values()),
                 accepted_correct_reference_fraction=v["accepted_correct"]/n if n else None)
    return v


def method_report(rows, temperatures, active, config, classes, totals=None):
    report = {}
    for m, t in temperatures.items():
        selection = {}
        for policy, agreement in POLICIES.items():
            threshold, curve = select_threshold(rows["validation"][m], config, agreement)
            selection[policy] = dict(threshold=threshold, validation_curve=curve)
        result = dict(temperature=t, selection=selection, splits={})
        for s in HELD_OUT:
            data = rows[s][m]
            matched = [r for r in data if r["available"] and r["reference_class"] is not None]
            ix = lambda value: classes.index(value)
            result["splits"][s] = {
                "conditional_calibration": calibrate([r["raw_probability"] for r in matched],
                    [ix(r["reference_class"]) for r in matched], t, active,
                    np.asarray([ix(r["predicted_class"]) for r in matched],dtype=int)),
                "ungated_available": report_scope(data, 0., False, totals[s][m] if totals else None),
                "policies": {},
            }
            for policy, agreement in POLICIES.items():
                threshold = selection[policy]["threshold"]
                for r in data:
                    reasons = review_reasons(r, threshold, agreement)
                    r.setdefault("policies", {})[policy] = dict(passes_research_gate=not reasons, reasons=reasons)
                report_by = {}
                for rid in sorted({r["record_id"] for r in data} | (set(totals[s][m]) if totals else set())):
                    report_by[rid] = report_scope([r for r in data if r["record_id"]==rid], threshold, agreement,
                        {rid:totals[s][m][rid]} if totals else None)
                by_class = {}
                for c in classes:
                    group = [r for r in data if r["reference_class"] == c]
                    item = risk(group, threshold, agreement)
                    ref_total = sum(x["reference_by_class"].get(c, 0) for x in totals[s][m].values()) if totals else len(group)
                    item.update(reference_total=ref_total,
                                accepted_correct_reference_fraction=item["accepted_correct"]/ref_total if ref_total else None)
                    by_class[str(c)] = item
                result["splits"][s]["policies"][policy] = dict(
                    aggregate=report_scope(data, threshold, agreement, totals[s][m] if totals else None),
                    per_record=report_by, by_reference_class=by_class)
        report[m] = result
    return report


def h8_review(directory, beat_rows):
    output = []
    for s in HELD_OUT:
        for m in BEAT_METHODS:
            lookup = {r["beat_id"]: r["policies"]["score_and_agreement"]["passes_research_gate"] for r in beat_rows[s][m]}
            for r in read_json(directory / f"patterns_{s}_{m}_argmax.json"):
                matches = {x["candidate_index"] for x in r["scores"]["exact_evidence"]["matches"]}
                for i,e in enumerate(r["candidate_events"]):
                    flags = member_review(e["member_beat_ids"], lookup, e["onset_censored"], e["offset_censored"])
                    output.append(dict(split=s, method=m, record_id=r["record_id"], candidate_id=e["candidate_id"],
                        kind=e["kind"], start_sample=e["start_sample"], end_sample_exclusive=e["end_sample_exclusive"],
                        source_fs_hz=r["source_fs_hz"], lead=r["lead"], member_beat_ids=e["member_beat_ids"],
                        onset_censored=e["onset_censored"], offset_censored=e["offset_censored"],
                        exact_reference_proxy_match=i in matches, **flags))
    return output


def h7_review(directory):
    output = []
    for s in HELD_OUT:
        for m in RHYTHM_METHODS:
            for r in read_json(directory / f"events_{s}_{m}_selected.json"):
                inf = read_json(directory / f"inference_{s}_{r['record_id']}_{r['excerpt_index']}.json")
                if (inf["record_id"], inf["split"], inf["excerpt_index"]) != (r["record_id"], s, r["excerpt_index"]):
                    raise ValueError("H7 event evidence identity mismatch")
                for e in r["candidate_events"]:
                    a, b = e["tile_start_index"], e["tile_end_index_exclusive"]
                    if not 0 <= a < b <= len(inf["tiles"]):
                        raise ValueError("H7 candidate outside tiles")
                    tiles = inf["tiles"][a:b]
                    if (tiles[0]["start_sample"], tiles[-1]["end_sample"]) != (e["start_sample"],e["end_sample"]):
                        raise ValueError("H7 candidate span mismatch")
                    flags = tile_review(tiles, RHYTHM_METHODS, e["onset_censored"], e["offset_censored"])
                    output.append(dict(split=s, method=m, record_id=r["record_id"], excerpt_index=r["excerpt_index"],
                        candidate_id=e["candidate_id"], start_sample=e["start_sample"], end_sample=e["end_sample"],
                        tile_start_index=a, tile_end_index_exclusive=b, source_fs_hz=r["source_fs_hz"],
                        lead=r["source_lead"], source_unit=inf["source_unit"],
                        onset_censored=e["onset_censored"], offset_censored=e["offset_censored"], **flags))
    return output


def summarize_events(events):
    out = {}
    for s in HELD_OUT:
        out[s] = {}
        for m in sorted({e["method"] for e in events}):
            rows = [e for e in events if e["split"]==s and e["method"]==m]
            out[s][m] = dict(candidates=len(rows), with_extra_flags=sum(bool(r["review_reasons"]) for r in rows),
                all_require_review=True, review_reason_counts=dict(Counter(x for r in rows for x in r["review_reasons"])))
    return out


def run(cfg, data_dir, h2_dir, h4_dir, h6_data_dir, h6_dir, h7_dir, h8_dir, out, commit):
    data_dir,h2_dir,h4_dir,h6_data_dir,h6_dir,h7_dir,h8_dir,out = map(Path,(data_dir,h2_dir,h4_dir,h6_data_dir,h6_dir,h7_dir,h8_dir,out))
    if out.exists():
        raise FileExistsError("Do not overwrite H9 run")
    if (not cfg["thresholds"] or cfg["thresholds"] != sorted(set(cfg["thresholds"]))
            or any(not 0<t<=1 for t in cfg["thresholds"])
            or not 0 < cfg["min_coverage"] <= 1 or not 0 <= cfg["max_selective_error"] <= 1
            or not isinstance(cfg["min_accepted"],int) or cfg["min_accepted"] < 1
            or cfg["matching_tolerance_ms"] != 50):
        raise ValueError("Invalid threshold grid")
    expected = {k:v["metrics_sha256"] for k,v in cfg["runs"].items()}
    for k,d in (("h2",h2_dir),("h4",h4_dir),("h6",h6_dir),("h7",h7_dir),("h8",h8_dir)):
        if hash_file(d/"metrics.json")!=expected[k]:
            raise ValueError(f"Wrong frozen {k} run")
    a = audit_h4(data_dir,h2_dir,h4_dir)
    h6_config = read_json(h6_dir/"metrics.json")["identity"]["config"]
    _, _, _, _, h6_manifest, _, _, pred, h6_audit = audit_h6(h6_config,h6_data_dir,h6_dir,expected["h6"])
    h7 = audit_archive(h7_dir,expected["h7"],37)
    h8 = audit_archive(h8_dir,expected["h8"],19)
    if (h8["h4_artifact_sha256"] != a["digests"] or h8["frozen_h2"] != a["metrics"]["frozen_h2"]
            or h7["identity"]["h6_audit"]["metrics_sha256"] != expected["h6"]):
        raise ValueError("Upstream artifact linkage mismatch")
    identity = dict(schema_version=cfg["schema_version"],purpose=cfg["purpose"],config=cfg,git_commit=commit,
                    versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
                    h4_audited_artifacts=a["digests"],h6_audit=h6_audit,
                    h7_artifact_count=len(h7["artifact_sha256"]), h8_artifact_count=len(h8["artifact_sha256"]),
                    auto_confirm_allowed=False)
    out.mkdir(parents=True,exist_ok=False)
    state = dict(identity=identity,status="running",started_utc=now())
    write_json(out/"run_manifest.json",state)
    try:
        beats, totals, bt = build_beat_rows(a,read_json(h2_dir/"predictions.json"),read_json(h4_dir/"cascade_predictions.json"),cfg)
        rhythms, rt = build_rhythm_rows(pred,cfg,h6_manifest["records"])
        beat_report = method_report(beats,bt,a["active"],cfg,list(BEAT_CLASSES),totals)
        rhythm_report = method_report(rhythms,rt,np.ones(2,dtype=bool),cfg,[0,1])
        e8,e7 = h8_review(h8_dir,beats),h7_review(h7_dir)
        for name,obj in (("decisions_h4.json",beats),("decisions_h6.json",rhythms),
                         ("event_review_h8.json",e8),("event_review_h7.json",e7)):
            write_json(out/name,obj)
        result = dict(status="complete",identity=identity,beat=beat_report,rhythm=rhythm_report,
                      event_flags=dict(h8=summarize_events(e8),h7=summarize_events(e7)),
                      limitations=["Exposed validation/test research samples; not independent or clinical evaluation",
                          "H4 temperatures fit reference-centered validation only, cascades exploratory transfer",
                          "Source annotation masks are retrospective evaluation scope, not learned SQI",
                          "H6 pure-window temperatures not transferred to H7 mixed continuous tiles",
                          "Review gate is not event confirmation or calibrated clinical risk; all candidates require review"],
                      artifact_sha256={p.name:hash_file(p) for p in sorted(out.glob("*.json")) if p.name!="run_manifest.json"})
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
    for k in ("config","dataset-dir","h2-run-dir","h4-run-dir","h6-dataset-dir","h6-run-dir","h7-run-dir","h8-run-dir","run-dir"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args()
    m=run(read_json(a.config),a.dataset_dir,a.h2_run_dir,a.h4_run_dir,a.h6_dataset_dir,a.h6_run_dir,a.h7_run_dir,a.h8_run_dir,a.run_dir,
          subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    for head in ("beat","rhythm"):
        for method,r in m[head].items():
            print(head,method,"T",r["temperature"],"test",r["splits"]["test"]["policies"]["score_and_agreement"]["aggregate"],flush=True)


if __name__=="__main__":
    main()
