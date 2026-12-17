"""Frozen H3 interval candidate audit; separate inference-like artifacts from reference evaluation."""
import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.data.ludb_training import load_source
from ecg_core.evaluation.intervals import associate, evaluate_record, blank, add, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_frozen(folder, cfg):
    p = Path(folder)
    if p.name != cfg["wave_run_id"]:
        raise ValueError("Unexpected H3 run")
    for filename, key in (("metrics.json", "wave_metrics_sha256"),
                          ("run_manifest.json", "wave_manifest_sha256"),
                          ("predictions.json", "wave_predictions_sha256")):
        if hash_file(p/filename) != cfg[key]:
            raise ValueError(f"Frozen H3 hash mismatch: {filename}")
    m, run, pred = (read(p/f) for f in ("metrics.json", "run_manifest.json", "predictions.json"))
    if (m["status"] != "complete" or run["status"] != "complete" or run["identity"] != m["identity"]
            or run["metrics_sha256"] != cfg["wave_metrics_sha256"]
            or m["identity"]["git_commit"] != cfg["wave_commit"] or pred["identity"] != m["identity"]
            or pred["selection"] != m["selection"] or pred["coordinate_system"] != "native_500_hz_source_samples"):
        raise ValueError("H3 identity mismatch")
    if set(m["artifact_sha256"]) != {"best.pt", "last.pt", "history.json", "selection.json", "predictions.json"}:
        raise ValueError("Unexpected H3 inventory")
    for f, digest in m["artifact_sha256"].items():
        if hash_file(p/f) != digest:
            raise ValueError(f"H3 artifact mismatch: {f}")
    return m, pred


def run(cfg, wave_dir, data_dir, run_dir, commit):
    m, pred = load_frozen(wave_dir, cfg)
    source_cfg = m["identity"]["config"]
    if (cfg["source_fs_hz"], cfg["source_samples"], cfg["match_iou"], cfg["association_rule"]) != (
            source_cfg["source_fs_hz"], source_cfg["source_samples"], source_cfg["match_iou"],
            "unique_nonoverlapping_wave_between_consecutive_qrs_anchors_v1"):
        raise ValueError("Unexpected fixed rule or input coordinates")
    _, records = load_source(data_dir, source_cfg)
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=False)
    identity = dict(config=cfg, git_commit=commit, source_run_id=source_cfg["source_run_id"],
                    source_split_sha256=source_cfg["source_split_sha256"],
                    versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                    auto_confirm_allowed=False)
    state = dict(identity=identity, status="running", started_utc=utc())
    write_json(out/"run_manifest.json", state)
    try:
        candidates, reports = {}, {}
        for split in ("validation", "test"):
            eligible = [r for r in records if r["split"] == split and r["annotation_status"] == "complete_triplets"]
            rows = pred["splits"][split]
            if [r["record_id"] for r in eligible] != [r["record_id"] for r in rows]:
                raise ValueError("H3 prediction membership mismatch")
            values = blank()
            candidates[split], detail = [], []
            for r, row in zip(eligible, rows):
                # Strip all evaluation-only fields before constructing interval candidates.
                waves = [{k: w[k] for k in ("wave", "onset_sample", "peak_sample", "offset_sample",
                          "end_sample_exclusive")} for w in row["candidates"]]
                measured = associate(waves, cfg["source_samples"], cfg["source_fs_hz"])
                candidates[split].append(dict(record_id=r["record_id"], source_fs_hz=cfg["source_fs_hz"],
                                              wave_candidates=waves, interval_candidates=measured))
                score = evaluate_record(r["waves"], waves, measured, cfg["source_samples"],
                                        cfg["source_fs_hz"], cfg["match_iou"])
                add(values, score)
                detail.append(dict(record_id=r["record_id"], metrics=summarize(score)))
            reports[split] = dict(records=len(rows), summary=summarize(values), per_record=detail,
                                  excluded=m["accounting"][split]["excluded"])
        write_json(out/"interval_candidates.json", dict(identity=identity, coordinate_system="native_source_samples",
                                                       splits=candidates, requires_review=True, auto_confirm_allowed=False))
        write_json(out/"evaluation.json", dict(identity=identity, reports=reports, retrospective=True))
        metrics = dict(status="complete", identity=identity,
                       reports={s: {k: v for k, v in r.items() if k != "per_record"} for s, r in reports.items()},
                       artifact_sha256={f: hash_file(out/f) for f in ("interval_candidates.json", "evaluation.json")},
                       limitations=["Retrospective exposed H3 validation/test; not independent new test",
                                    "Strict unique geometric associations, missed/extra QRS anchors may distort gaps",
                                    "Errors conditional on correct wave links; coverage and all rejection counts required",
                                    "No calibrated confidence, QTc, clinical cutoffs or diagnosis; single static lead II"])
        write_json(out/"metrics.json", metrics)
        state.update(status="complete", completed_utc=utc(), metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json", state)
        for s, r in metrics["reports"].items():
            for k, v in r["summary"].items():
                print(s, k, "correct link", v["correct_link"], "/", v["reference_available"],
                      "conditional MAE (ms)", v["conditional_mae_ms"], "emitted", v["emitted"], "/", v["predicted_qrs"])
        print("H3_MEASURE_READY_FOR_REVIEW", out, flush=True)
        return metrics
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(out/"run_manifest.json", state)
        raise


def main():
    p = argparse.ArgumentParser()
    for k in ("config", "wave-dir", "data-dir", "run-dir"):
        p.add_argument("--"+k, required=True)
    a = p.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run(read(Path(a.config)), a.wave_dir, a.data_dir, a.run_dir, commit)


if __name__ == "__main__":
    main()
