"""Read-only verification of frozen H4 artifacts against original H2 cache.

Never uses labels for inference. Raw probabilities remain uncalibrated.
"""
from pathlib import Path
import json
import numpy as np

from ecg_core.data.beat import build_oracle_dataset, extract_record, inventory
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.data.butqdb import hash_file
from ecg_core.evaluation.beat import classification_metrics, by_subject, cascade_scores, aggregate_cascade
from ecg_core.training.beat import check_h2_run

SPLITS = ("train", "validation", "test")
HELD_OUT = ("validation", "test")
DETECTORS = ("xqrs", "neural")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_probabilities(published, rows, active_classes):
    """Check exact observation identity and probability/class alignment."""
    if len(published) != len(rows):
        raise ValueError("H4 prediction count differs from original observations")
    for saved, expected in zip(published, rows):
        for k, v in expected.items():
            if k == "rr_features":
                if not np.allclose(saved[k], v, rtol=1e-6, atol=1e-7):
                    raise ValueError("H4 RR mismatch")
            elif saved[k] != v:
                raise ValueError(f"H4 prediction identity mismatch: {k}")
    p = np.asarray([r["class_probabilities"] for r in published], dtype=np.float64).reshape(-1, len(BEAT_CLASSES))
    if (not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
            or np.any(p[:, ~active_classes] != 0)):
        raise ValueError("Invalid H4 probabilities")
    classes = p.argmax(axis=1)
    if [BEAT_CLASSES[i] for i in classes] != [r["predicted_class"] for r in published]:
        raise ValueError("H4 probabilities do not reproduce saved classes")
    return p


def audit_h4(data_dir, h2_dir, h4_dir):
    d, h2, h4 = map(Path, (data_dir, h2_dir, h4_dir))
    metrics = read_json(h4/"metrics.json")
    run = read_json(h4/"run_manifest.json")
    history = read_json(h4/"history.json")
    index = read_json(h4/"morph_embedding_index.json")
    if (metrics["status"] != "passed" or run["status"] != "passed"
            or metrics["purpose"] != "h4_reference_centered_beat_research_pilot"
            or metrics["model_version"] != "h4_morph_rr_v1"
            or metrics["classes"] != list(BEAT_CLASSES)):
        raise ValueError("Unexpected H4 schema, purpose or completion state")
    for k in ("git_commit", "dataset_manifest_sha256", "dataset_data_sha256", "split_sha256",
              "config", "label_version", "model_version", "frozen_h2", "best_epoch", "dataset_inventory"):
        if run[k] != metrics[k]:
            raise ValueError(f"H4 run manifest mismatch: {k}")
    if (history["best_epoch"] != metrics["best_epoch"]
            or len(history["epochs"]) != metrics["epochs_completed"]
            or [r["epoch"] for r in history["epochs"]] != list(range(1, metrics["epochs_completed"]+1))
            or max(history["epochs"], key=lambda x:x["validation_macro_f1_reference_present"])["epoch"] != metrics["best_epoch"]):
        raise ValueError("H4 history/checkpoint selection mismatch")
    parts, records, data_manifest, exclusions = build_oracle_dataset(d, metrics["config"])
    if (metrics["dataset_manifest_sha256"] != hash_file(d/"manifest.json")
            or metrics["dataset_data_sha256"] != data_manifest["data_sha256"]
            or metrics["split_sha256"] != data_manifest["split_sha256"]
            or metrics["label_version"] != data_manifest["label_version"]
            or metrics["frozen_h2"] != check_h2_run(h2, d, data_manifest)
            or metrics["dataset_inventory"] != inventory(parts)
            or metrics["reference_exclusions"] != exclusions):
        raise ValueError("H4 input cache, split or frozen detector identity mismatch")
    active = np.isin(BEAT_CLASSES, metrics["active_train_classes"])
    if not np.array_equal(active, np.bincount(parts["train"][2], minlength=len(BEAT_CLASSES)) > 0):
        raise ValueError("H4 trained classes mismatch")
    if (index["class_order"] != list(BEAT_CLASSES) or index["model_version"] != metrics["model_version"]
            or index["embedding_sha256"] != hash_file(h4/"morph_embeddings.npz")
            or set(index["split_rows"]) != set(SPLITS)):
        raise ValueError("H4 embedding identity mismatch")
    with np.load(h4/"morph_embeddings.npz", allow_pickle=False) as file:
        if set(file.files) != set(SPLITS):
            raise ValueError("H4 embedding split mismatch")
        embeddings = {s:file[s] for s in SPLITS}
    for s, (_, _, _, rows) in parts.items():
        expected = [{k:r[k] for k in ("record_id", "patient_group", "source_sample", "reference_class")} for r in rows]
        if expected != index["split_rows"][s]:
            raise ValueError("H4 embedding row index differs from original reference coordinates")
        v = embeddings[s]
        if v.shape != (len(rows), 128) or not np.isfinite(v).all() or not np.allclose(
                np.linalg.norm(v,axis=1), 1.0, atol=1e-5):
            raise ValueError("Invalid H4 embedding shape or norm")
    oracle = read_json(h4/"oracle_predictions.json")
    cascade = read_json(h4/"cascade_predictions.json")
    h2_positions = read_json(h2/"predictions.json")
    if set(oracle) != set(HELD_OUT) or set(cascade)!=set(DETECTORS):
        raise ValueError("H4 prediction file split/method mismatch")
    detected = {}
    for s in HELD_OUT:
        _, _, y, rows = parts[s]
        for method in ("neural", "baseline"):
            p = check_probabilities(oracle[s][method], rows, active)
            q = p.argmax(axis=1)
            expected = metrics["oracle"][method][s]
            if classification_metrics(y,q,active) != expected["overall"] or by_subject(y,q,rows,active)!= expected["by_subject"]:
                raise ValueError("H4 oracle score mismatch")
        for method in DETECTORS:
            selected = {rid:(a,r) for rid,(a,r) in records.items() if r["split"] == s}
            if set(selected) != set(cascade[method][s]) or set(selected) != set(h2_positions[s][method]):
                raise ValueError("H4 cascade record inventory mismatch")
            scores,groups,detected_rows = [],{},{}
            for rid,(a,r) in selected.items():
                position = np.asarray(h2_positions[s][method][rid])
                if position.ndim != 1 or (len(position) and position.dtype.kind not in "iu"):
                    raise ValueError("Invalid frozen H2 coordinate type")
                position=position.astype(np.int64)
                x,rr,_,rows,excluded = extract_record(a,r,position,metrics["config"])
                p=check_probabilities(cascade[method][s][rid],rows,active)
                src=np.array([z["source_sample"] for z in rows],dtype=np.int64)
                q=cascade_scores(a,src,p.argmax(axis=1),active,metrics["config"]["cascade_tolerance_ms"])
                expected=metrics["cascade"][method][s]["records"][rid]
                if {**aggregate_cascade([q],active),"excluded_predictions":excluded} != expected:
                    raise ValueError("H4 cascade record score mismatch")
                scores.append(q);groups.setdefault(r["patient_group"],[]).append(q)
                detected_rows[rid]=(x,rr,rows,p)
            expected=metrics["cascade"][method][s]
            if (aggregate_cascade(scores,active)!=expected["overall"] or
                    {g:aggregate_cascade(v,active) for g,v in sorted(groups.items())}!=expected["by_subject"]):
                raise ValueError("H4 cascade aggregate or by-subject score mismatch")
            detected[(method,s)]=detected_rows
    return {"metrics":metrics,"parts":parts,"records":records,"embeddings":embeddings,
            "detected":detected,"oracle":oracle,"active":active,"source_manifest":data_manifest,
            "digests":{f:hash_file(h4/f) for f in ("metrics.json","run_manifest.json","history.json",
                "morph_embedding_index.json","morph_embeddings.npz","oracle_predictions.json","cascade_predictions.json")}}
