"""Native-coordinate H3 training targets. Unknown annotations are not negatives."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ecg_core.data.butqdb import hash_file
from ecg_core.data.ludb_delineation import SPLITS, parse_triplets, split_records

CLASSES = ("P", "QRS", "T")
TRANSITIONS = {("P", "QRS"), ("QRS", "T"), ("T", "P")}


def load_source(folder, cfg):
    """Fail closed if the independently reviewed source release has changed."""
    folder = Path(folder)
    if folder.name != cfg["source_run_id"]:
        raise ValueError("Unexpected source run")
    for filename, key in (("metrics.json", "source_metrics_sha256"),
                          ("dataset_manifest.json", "source_manifest_sha256"),
                          ("lead_ii_signals.npz", "source_cache_sha256")):
        if hash_file(folder / filename) != cfg[key]:
            raise ValueError(f"Source hash mismatch: {filename}")
    metrics = json.loads((folder / "metrics.json").read_text())
    run = json.loads((folder / "run_manifest.json").read_text())
    source = json.loads((folder / "dataset_manifest.json").read_text())
    if (metrics["status"] != "complete" or run["status"] != "complete"
            or run["identity"] != metrics["identity"]
            or metrics["identity"]["git_commit"] != cfg["source_commit"]
            or metrics["artifact_sha256"] != {
                "dataset_manifest.json": cfg["source_manifest_sha256"],
                "lead_ii_signals.npz": cfg["source_cache_sha256"]}
            or source["split_sha256"] != cfg["source_split_sha256"]
            or source["signal_cache_sha256"] != cfg["source_cache_sha256"]
            or (source["dataset"], source["version"]) != ("ludb", "1.0.1")):
        raise ValueError("Source identity mismatch")
    source_cfg = metrics["identity"]["config"]
    ids = [str(i) for i in range(1, 201)]
    split = split_records(ids, source_cfg["split_salt"], source_cfg["split_counts"])
    if hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest() != cfg["source_split_sha256"]:
        raise ValueError("Split hash mismatch")
    with np.load(folder / "lead_ii_signals.npz", allow_pickle=False) as z:
        signals = z["signals"]
        if z["record_ids"].tolist() != ids:
            raise ValueError("Source rows do not match")
    if (signals.shape != (200, cfg["source_samples"]) or signals.dtype != np.dtype("<f4")
            or not np.isfinite(signals).all() or len(source["records"]) != 200):
        raise ValueError("Invalid source arrays")
    seen = set()
    for i, r in enumerate(source["records"]):
        rid = ids[i]
        raw = r["raw_annotations"]
        rebuilt, waves, unparsed = parse_triplets([a["source_sample"] for a in raw],
                                                   [a["symbol"] for a in raw], len(signals[i]))
        sig_hash = hashlib.sha256(signals[i].astype("<f4").tobytes()).hexdigest()
        ann_hash = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if (r["record_id"] != rid or r["record_group"] != f"ludb:{rid}" or r["row_index"] != i
                or r["split"] != split[rid] or r["source_fs_hz"] != cfg["source_fs_hz"]
                or r["source_lead"].strip().lower() != "ii" or r["annotation_extension"] != "ii"
                or r["unit"] != "mV" or r["start_sample"] != 0 or r["end_sample"] != len(signals[i])
                or sig_hash != r["signal_sha256"] or sig_hash in seen
                or ann_hash != r["annotations_sha256"] or rebuilt != raw or waves != r["waves"]
                or unparsed != r["unparsed_indices"] or r["annotation_status"] != (
                    "complete_triplets" if raw and waves and not unparsed else "requires_review")):
            raise ValueError(f"Source record mismatch: {rid}")
        seen.add(sig_hash)
    return signals, source["records"]


def make_targets(record, length, radius):
    """Return 3 segmentation + 3 peak channels, and class-specific supervision masks.

    Within a bounded, adjacent canonical transition, the two marked waves
    and intervening interval are an explicit *proxy* for background of each
    other. Outside these scopes no negative or absent-wave label is inferred.
    """
    if record["annotation_status"] != "complete_triplets":
        raise ValueError("Unparsed annotations require review")
    waves = record["waves"]
    y = np.zeros((6, length), dtype=np.float32)
    mask = np.zeros((3, length), dtype=np.float32)
    prev = None
    for w in waves:
        k = CLASSES.index(w["wave"])
        a, p, b = (w["onset_sample"], w["peak_sample"], w["offset_sample"])
        if (not 0 <= a <= p <= b < length or a == b or w["end_sample_exclusive"] != b + 1
                or (prev is not None and prev["offset_sample"] >= a)):
            raise ValueError("Invalid or overlapping manual waves")
        y[k, a:b+1] = 1
        y[k+3, max(a, p-radius):min(b+1, p+radius+1)] = 1
        mask[k, a:b+1] = 1
        if prev is not None and (prev["wave"], w["wave"]) in TRANSITIONS:
            j = CLASSES.index(prev["wave"])
            mask[[j, k], prev["onset_sample"]:b+1] = 1
        prev = w
    if not mask.any():
        raise ValueError("No supervised landmarks")
    return y, np.concatenate((mask, mask), axis=0)


def normalized(signal):
    """Waveform-only normalization; no reference labels or split statistics."""
    x = np.asarray(signal, dtype=np.float32)
    return np.clip((x - np.median(x)) / max(float(np.std(x)), 0.05), -8, 8).astype(np.float32)


def prepare_arrays(signals, records, cfg):
    subsets = {s: {"records": [], "x": [], "y": [], "mask": [], "excluded": []} for s in SPLITS}
    for x, r in zip(signals, records):
        sub = subsets[r["split"]]
        if r["annotation_status"] != "complete_triplets":
            sub["excluded"].append({"record_id": r["record_id"], "reason": "unparsed_manual_markers",
                                    "unparsed_count": len(r["unparsed_indices"])})
            continue
        y, m = make_targets(r, len(x), cfg["peak_radius_samples"])
        sub["records"].append(r)
        sub["x"].append(normalized(x)[None, :])
        sub["y"].append(y)
        sub["mask"].append(m)
    for sub in subsets.values():
        for key in ("x", "y", "mask"):
            sub[key] = np.stack(sub[key])
        if not np.all(sub["mask"].sum(axis=(0, 2)) > 0):
            raise ValueError("Missing class supervision in split")
    return subsets
