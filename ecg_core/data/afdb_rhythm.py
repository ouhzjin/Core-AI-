"""Bounded AFDB rhythm pilot. Record groups are patient proxies, not verified identities."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from .contracts import to_mv
from ..evaluation.qrs import detect_xqrs

CLASSES = {"(N": 0, "(AFIB": 1}
SPLITS = ("train", "validation", "test")
RECORDS = set("00735 03665 04015 04043 04048 04126 04746 04908 04936 05091 05121 05261 06426 06453 06995 07162 07859 07879 07910 08215 08219 08378 08405 08434 08455".split())
EXCLUDED = {"00735", "03665", "04043", "08405", "08434"}
RR_NAMES = ["beat_rate_hz", "mean_rr_s", "median_rr_s", "std_rr_s",
            "cv_rr", "rmssd_s", "pnn50", "median_abs_rr_diff_s", "rr_valid"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def validate_config(c):
    if (c["schema_version"], c["dataset"], c["version"], c["pn_dir"],
        c["sampling_rate_hz"], c["lead_index"], c["window_seconds"],
        c["class_names"]) != ("0.1.0", "afdb", "1.0.0", "afdb/1.0.0",
                              250, 0, 30, ["OTHER_RHYTHM_N", "AFIB"]):
        raise ValueError("Unsupported H6 source protocol")
    groups = c["split_groups"]
    if set(groups) != set(SPLITS) or set(c["excluded_records"]) != EXCLUDED:
        raise ValueError("Unexpected split or excluded inventory")
    flat = [r for s in SPLITS for r in groups[s]]
    if tuple(len(groups[s]) for s in SPLITS) != (12, 4, 4) or len(set(flat)) != len(flat) or set(flat) != RECORDS-EXCLUDED:
        raise ValueError("Record groups incomplete or overlapping")
    if not (1 <= c["windows_per_block"] <= 4 and
            1 <= c["max_blocks_per_class_per_record"] <= 10):
        raise ValueError("Bounded read limits required")


def rhythm_intervals(samples, symbols, notes, length):
    """Source-native half-open annotation intervals; unknown/prefix is never N."""
    if not len(samples) == len(symbols) == len(notes) or length <= 0:
        raise ValueError("Invalid annotation arrays or length")
    markers = {}
    last = -1
    for pos, symbol, note in zip(samples, symbols, notes):
        if not isinstance(pos, (int, np.integer)) or not 0 <= pos <= length or pos < last:
            raise ValueError("Invalid annotation coordinate")
        last = pos
        if symbol != "+":
            continue
        token = str(note).replace("\x00", "").strip() or "UNKNOWN"
        if pos in markers and markers[pos] != token:
            raise ValueError("Conflicting rhythm markers at same coordinate")
        markers[int(pos)] = token
    if not markers:
        raise ValueError("No source rhythm markers")
    result = []
    start, token = 0, "UNANNOTATED"
    for pos, next_token in sorted(markers.items()):
        if pos > start:
            result.append((start, pos, token))
        start, token = pos, next_token
    if length > start:
        result.append((start, length, token))
    return result


def select_blocks(intervals, size, max_windows, max_blocks):
    """Only wholly labeled grid windows; no cross-boundary windows."""
    by_class = {0: [], 1: []}
    eligible = Counter()
    for start, end, token in intervals:
        if token not in CLASSES:
            continue
        y = CLASSES[token]
        starts = list(range(((start+size-1)//size)*size, end-size+1, size))
        eligible[str(y)] += len(starts)
        by_class[y].extend((part[0], part[-1]+size, y, token)
                           for i in range(0, len(starts), max_windows)
                           if (part := starts[i:i+max_windows]))
    chosen = []
    for y, blocks in by_class.items():
        count = min(max_blocks, len(blocks))
        if count:
            # Evenly spaced across chronological candidates; no detector/score tuning.
            idx = np.linspace(0, len(blocks)-1, count, dtype=int) if count > 1 else [0]
            chosen.extend(blocks[i] for i in idx)
    return sorted(chosen), dict(eligible)


def bad_signal(x, fs):
    if not np.isfinite(x).all():
        return "nonfinite"
    # Long exact constant sequence, including digital zero blocks.
    # This is NOT a full signal-quality detector.
    changes = np.flatnonzero(np.diff(x) != 0)+1
    if np.diff(np.r_[0, changes, len(x)]).max() >= round(.5*fs):
        return "flat_0p5s"
    return None


def rr_features(x, fs, detector=detect_xqrs):
    """Reference-free per-window features; retain missingness and status."""
    out = np.zeros(len(RR_NAMES), dtype=np.float32)
    try:
        beats = np.asarray(detector(x, fs))
        if (beats.ndim != 1 or not np.issubdtype(beats.dtype, np.integer) or
            np.any(beats < 0) or np.any(beats >= len(x)) or np.any(np.diff(beats) <= 0)):
            return out, "invalid_detector_output"
    except (ValueError, RuntimeError, IndexError, ZeroDivisionError, FloatingPointError):
        return out, "detector_error"
    out[0] = len(beats)/(len(x)/fs)
    rr = np.diff(beats)/fs
    if len(rr) < 4:
        return out, "insufficient_rr"
    d = np.diff(rr)
    out[1:] = [rr.mean(), np.median(rr), rr.std(), rr.std()/rr.mean(),
               np.sqrt(np.mean(d*d)), np.mean(np.abs(d) > .05),
               np.median(np.abs(d)), 1]
    return out, "valid"


def prepare_dataset(c, target, wfdb_module=None, detector=detect_xqrs, provenance=None):
    validate_config(c)
    if wfdb_module is None:
        import wfdb as wfdb_module
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "preparing", "config": c, "groups": c["split_groups"],
                "group_identity": "record_id_proxy_patient_identity_unverified",
                "rr_feature_names": RR_NAMES, "records": {}, "rows": [],
                "source": "https://physionet.org/content/afdb/1.0.0/",
                "reference": "manual .atr + rhythm markers; no .qrs/.qrsc used",
                "preparation_provenance": provenance or {"mode":"test_or_library_call"}}
    signals, features, labels = [], [], []
    fs = c["sampling_rate_hz"]
    size = fs*c["window_seconds"]
    try:
        for split in SPLITS:
            for rid in c["split_groups"][split]:
                h = wfdb_module.rdheader(rid, pn_dir=c["pn_dir"])
                if h.fs != fs or h.n_sig < 1 or h.sig_len < size:
                    raise ValueError(f"{rid}: unexpected source header")
                a = wfdb_module.rdann(rid, "atr", pn_dir=c["pn_dir"])
                intervals = rhythm_intervals(a.sample, a.symbol, a.aux_note, h.sig_len)
                blocks, eligible = select_blocks(intervals, size, c["windows_per_block"],
                                                  c["max_blocks_per_class_per_record"])
                meta = {"split": split, "length": int(h.sig_len), "source_fs_hz": fs,
                        "source_lead": h.sig_name[0], "source_unit": h.units[0],
                        "intervals": intervals, "eligible_grid_windows": eligible,
                        "selected_blocks": blocks, "excluded_windows": [], "accepted_windows": 0}
                manifest["records"][rid] = meta
                for start, end, y, token in blocks:
                    rec = wfdb_module.rdrecord(rid, pn_dir=c["pn_dir"], sampfrom=start,
                                               sampto=end, channels=[0], physical=True)
                    if rec.fs != fs or rec.sig_name[0] != h.sig_name[0] or rec.units[0] != h.units[0]:
                        raise ValueError(f"{rid}: inconsistent lead, unit or rate")
                    data = np.asarray(to_mv(rec.p_signal[:, 0], rec.units[0]), dtype=np.float32)
                    if data.shape != (end-start,):
                        raise ValueError(f"{rid}: unexpected read size")
                    for pos in range(start, end, size):
                        x = data[pos-start:pos-start+size]
                        reason = bad_signal(x, fs)
                        if reason:
                            meta["excluded_windows"].append({"start_sample": pos, "end_sample": pos+size, "reason": reason, "source_label": token})
                            continue
                        feat, status = rr_features(x, fs, detector)
                        manifest["rows"].append({"record_id": rid, "split": split,
                          "start_sample": pos, "end_sample": pos+size, "source_label": token,
                          "label": y, "rr_status": status})
                        signals.append(x.copy())
                        features.append(feat)
                        labels.append(y)
                        meta["accepted_windows"] += 1
                print(rid, split, "accepted", meta["accepted_windows"], "excluded", len(meta["excluded_windows"]), flush=True)
                write_json(target/"manifest.json", manifest)
        for split in SPLITS:
            support = Counter(row["label"] for row in manifest["rows"] if row["split"] == split)
            if set(support) != {0, 1}:
                raise ValueError(f"{split}: both classes required; fixed split not changed")
        np.savez_compressed(target/"signals.npz", signals=np.stack(signals),
                            rr=np.stack(features), labels=np.asarray(labels, dtype=np.int64))
        manifest["data_sha256"] = sha256(target/"signals.npz")
        manifest["status"] = "complete"
        write_json(target/"manifest.json", manifest)
        load_dataset(c, target)
        return manifest
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json(target/"manifest.json", manifest)
        raise


def load_dataset(c, target):
    validate_config(c)
    target = Path(target)
    m = json.loads((target/"manifest.json").read_text())
    if (m["status"] != "complete" or m["config"] != c or m["groups"] != c["split_groups"]
        or m["rr_feature_names"] != RR_NAMES or m["data_sha256"] != sha256(target/"signals.npz")
        or set(m["records"]) != RECORDS-EXCLUDED):
        raise ValueError("Dataset hash, config or inventory mismatch")
    with np.load(target/"signals.npz", allow_pickle=False) as z:
        x, rr, y = z["signals"], z["rr"], z["labels"]
    n, size = len(m["rows"]), c["sampling_rate_hz"]*c["window_seconds"]
    if (x.shape != (n, size) or rr.shape != (n, len(RR_NAMES)) or y.shape != (n,)
        or x.dtype != np.float32 or rr.dtype != np.float32 or y.dtype != np.int64
        or not np.isfinite(x).all() or not np.isfinite(rr).all()):
        raise ValueError("Invalid cached arrays")
    expected = {}
    for split in SPLITS:
        for rid in c["split_groups"][split]:
            rec = m["records"][rid]
            intervals = rec["intervals"]
            if (rec["split"] != split or rec["source_fs_hz"] != c["sampling_rate_hz"]
                or not intervals or intervals[0][0] != 0 or intervals[-1][1] != rec["length"]
                or any(s >= e for s,e,_ in intervals)
                or any(a[1] != b[0] for a,b in zip(intervals, intervals[1:]))):
                raise ValueError("Invalid source record provenance")
            blocks, eligible = select_blocks(intervals, size, c["windows_per_block"], c["max_blocks_per_class_per_record"])
            if [list(b) for b in blocks] != rec["selected_blocks"] or eligible != rec["eligible_grid_windows"]:
                raise ValueError("Selection mismatch")
            skipped = {a["start_sample"]: a for a in rec["excluded_windows"]}
            if len(skipped) != len(rec["excluded_windows"]):
                raise ValueError("Duplicate rejected window")
            count = 0
            for start,end,label,token in blocks:
                for pos in range(start,end,size):
                    if pos in skipped:
                        exc = skipped.pop(pos)
                        if exc["end_sample"] != pos+size or exc["source_label"] != token or exc["reason"] not in ("nonfinite","flat_0p5s"):
                            raise ValueError("Invalid excluded window")
                    else:
                        expected[(rid,pos)] = (split,label,token)
                        count += 1
            if skipped or count != rec["accepted_windows"]:
                raise ValueError("Window coverage mismatch")
    for i,row in enumerate(m["rows"]):
        key = (row["record_id"], row["start_sample"])
        if (expected.pop(key, None) != (row["split"],row["label"],row["source_label"]) or
            row["end_sample"] != row["start_sample"]+size or y[i] != row["label"] or
            row["rr_status"] not in ("valid","detector_error","invalid_detector_output","insufficient_rr") or
            rr[i,-1] != int(row["rr_status"] == "valid") or bad_signal(x[i],c["sampling_rate_hz"])):
            raise ValueError("Invalid cached row coordinate, signal or label")
    if expected:
        raise ValueError("Missing cached rows")
    indices = {s: np.asarray([i for i,r in enumerate(m["rows"]) if r["split"] == s],dtype=int) for s in SPLITS}
    if any(set(y[idx]) != {0,1} for idx in indices.values()):
        raise ValueError("Both classes required on each split")
    return x, rr, y, indices, m
