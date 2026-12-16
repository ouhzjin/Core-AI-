"""BUT QDB 1.0.0 consensus labels and bounded public waveform reads.

Source: PhysioNet DOI 10.13026/kah4-0w24 (CC BY 4.0).
CSV intervals are 1-based inclusive (see the dataset ann_reader.m).
Internal intervals are 0-based half-open. Class 0/absent is NOT a training target.
"""
from dataclasses import dataclass
from hashlib import sha256
import csv
import io
import json
import time
from pathlib import Path
from urllib.request import urlopen
from datetime import datetime, timezone

import numpy as np
from scipy.signal import resample_poly

from .contracts import to_mv

DATASET_URL = "https://physionet.org/content/butqdb/1.0.0/"
FILES_URL = "https://physionet.org/files/butqdb/1.0.0/"
RECORDS = ("100001", "100002", "103001", "103002", "103003", "104001",
           "105001", "111001", "113001", "114001", "115001", "118001",
           "121001", "122001", "123001", "124001", "125001", "126001")
SPLITS = ("train", "validation", "test")
CLASS_NAMES = ("waveforms_visible", "qrs_visible", "qrs_unreliable")
SOURCE_FS, WORK_FS = 1000, 250


@dataclass(frozen=True)
class Interval:
    start: int
    end: int
    quality: int  # original 1/2/3, or 0 for unannotated


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    quality: int


def subject_id(record_id: str) -> str:
    if record_id not in RECORDS:
        raise ValueError(f"Not a recognized BUT QDB 1.0.0 recording: {record_id}")
    return record_id[:3]


def split_digest(config: dict) -> str:
    return sha256(json.dumps(config["subject_split"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_split(config: dict) -> dict[str, str]:
    """Every subject assigned once; all repeated measurements follow that subject."""
    mapping = {}
    groups = config["subject_split"]
    if set(groups) != set(SPLITS):
        raise ValueError("Expected train/validation/test subject lists")
    for split in SPLITS:
        if not groups[split]:
            raise ValueError(f"Empty {split} group")
        for subject in groups[split]:
            if subject in mapping:
                raise ValueError(f"Subject {subject} appears more than once")
            mapping[subject] = split
    if set(mapping) != {subject_id(r) for r in RECORDS}:
        raise ValueError("Split must account for every BUT QDB 1.0.0 subject")
    return mapping


def _missing(value: str) -> bool:
    return value.strip().lower() in ("", "nan", "na")


def _integer(value: str) -> int:
    number = float(value)
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"Non-integer annotation {value!r}")
    return int(number)


def parse_consensus_csv(text: str) -> list[Interval]:
    """Parse last three fields of the headerless 12-column source table."""
    intervals = []
    for row_no, row in enumerate(csv.reader(io.StringIO(text.lstrip("\ufeff"))), 1):
        if not row or all(_missing(v) for v in row):
            continue
        if len(row) != 12:
            raise ValueError(f"Expected 12 annotation columns at row {row_no}")
        triplet = row[9:12]
        if all(_missing(v) for v in triplet):
            continue
        if any(_missing(v) for v in triplet):
            raise ValueError(f"Incomplete consensus interval at row {row_no}")
        start, end, quality = map(_integer, triplet)
        if start < 1 or end < start or quality not in (0, 1, 2, 3):
            raise ValueError(f"Invalid consensus interval at row {row_no}")
        item = Interval(start - 1, end, quality)
        if intervals and intervals[-1].end > item.start:
            raise ValueError(f"Overlapping or unsorted consensus at row {row_no}")
        if intervals and intervals[-1].end == item.start and intervals[-1].quality == quality:
            intervals[-1] = Interval(intervals[-1].start, item.end, quality)
        else:
            intervals.append(item)
    if not intervals:
        raise ValueError("No consensus intervals found")
    return intervals


def stable_seed(seed: int, key: str) -> int:
    return int.from_bytes(sha256(f"{seed}:{key}".encode()).digest()[:8], "big")


def select_blocks(intervals: list[Interval], window_samples: int,
                  max_blocks: int, max_windows: int, seed: int) -> list[Block]:
    """Pick non-overlapping homogeneous grid windows, capped per class/record.

    Sample blocks without replacement, rather than reading a whole day into memory.
    Windows with mixed quality or no consensus are excluded, never labelled clean.
    """
    if min(window_samples, max_blocks, max_windows) <= 0:
        raise ValueError("Invalid block budget")
    candidates = {q: [] for q in (1, 2, 3)}
    for item in intervals:
        if item.quality == 0:
            continue
        start = ((item.start + window_samples - 1) // window_samples) * window_samples
        stop = (item.end // window_samples) * window_samples
        size = window_samples * max_windows
        for a in range(start, stop, size):
            candidates[item.quality].append(Block(a, min(a + size, stop), item.quality))
    rng = np.random.default_rng(seed)
    selected = []
    for q, blocks in candidates.items():
        if len(blocks) > max_blocks:
            indices = rng.choice(len(blocks), max_blocks, replace=False)
            selected.extend(blocks[int(i)] for i in indices)
        else:
            selected.extend(blocks)
    return sorted(selected, key=lambda b: b.start)


def validate_config(config: dict) -> dict[str, str]:
    if (config["purpose"], config["dataset"], config["version"]) != (
            "h1_quality_research_pilot", "butqdb", "1.0.0"):
        raise ValueError("Only the versioned public BUT QDB pilot is supported")
    if (config["source_sampling_rate_hz"], config["work_sampling_rate_hz"]) != (SOURCE_FS, WORK_FS):
        raise ValueError("Unexpected sample rate")
    if config["window_seconds"] != 8:
        raise ValueError("This pilot is versioned for 8-second windows")
    for key, limit in (("max_blocks_per_record_class", 4), ("max_windows_per_block", 8)):
        if not isinstance(config[key], int) or not 1 <= config[key] <= limit:
            raise ValueError(f"{key} exceeds the bounded pilot budget")
    return validate_split(config)


def retry(operation, attempts=3):
    for i in range(attempts):
        try:
            return operation()
        except (OSError, ValueError, RuntimeError):
            if i == attempts-1:
                raise
            time.sleep(2 ** i)


def fetch_annotations(record_id: str) -> tuple[list[Interval], str]:
    subject_id(record_id)
    url = FILES_URL + f"{record_id}/{record_id}_ANN.csv"
    def read():
        with urlopen(url, timeout=40) as response:
            payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("Unexpected annotation payload larger than 2 MB")
        return payload
    raw = retry(read)
    return parse_consensus_csv(raw.decode("utf-8-sig")), sha256(raw).hexdigest()


def read_header(record_id: str):
    import wfdb
    subject_id(record_id)
    header = retry(lambda: wfdb.rdheader(record_id+"_ECG", pn_dir=f"butqdb/1.0.0/{record_id}"))
    if header.fs != SOURCE_FS or header.n_sig != 1 or not header.sig_len:
        raise ValueError(f"Unexpected BUT QDB ECG metadata: {record_id}")
    return header


def read_block(record_id: str, block: Block, header) -> np.ndarray:
    import wfdb
    if not (0 <= block.start < block.end <= header.sig_len):
        raise ValueError(f"Interval outside source recording: {record_id}")
    record = retry(lambda: wfdb.rdrecord(record_id+"_ECG", pn_dir=f"butqdb/1.0.0/{record_id}",
                                          sampfrom=block.start, sampto=block.end,
                                          channels=[0], physical=True))
    if record.fs != SOURCE_FS or record.n_sig != 1 or record.units[0] != header.units[0]:
        raise ValueError("Source metadata changed during read")
    raw = to_mv(record.p_signal[:, 0], record.units[0])
    if raw.shape != (block.end-block.start,):
        raise ValueError("Unexpected range length from source")
    return raw


def resample_window(raw: np.ndarray) -> np.ndarray:
    if raw.shape != (8*SOURCE_FS,) or not np.isfinite(raw).all():
        raise ValueError("Window must be contiguous, 8 seconds and finite")
    signal = resample_poly(raw, 1, 4).astype(np.float32)
    if signal.shape != (8*WORK_FS,) or not np.isfinite(signal).all():
        raise ValueError("Unexpected resampled signal")
    return signal


def hash_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def prepare_dataset(config: dict, out: Path, commit: str, versions: dict) -> dict:
    mapping = validate_config(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows, signals, records = [], [], []
    window_samples = SOURCE_FS*config["window_seconds"]
    try:
        for rid in RECORDS:
            print(f"Preparing {rid} ({mapping[subject_id(rid)]})", flush=True)
            intervals, csv_hash = fetch_annotations(rid)
            header = read_header(rid)
            if any(i.end > header.sig_len for i in intervals):
                raise ValueError(f"Annotation outside source length: {rid}")
            blocks = select_blocks(intervals, window_samples, config["max_blocks_per_record_class"],
                                   config["max_windows_per_block"], stable_seed(config["seed"], rid))
            record_info = {
                "record_id": rid, "patient_group": f"butqdb:{subject_id(rid)}",
                "split": mapping[subject_id(rid)], "annotation_sha256": csv_hash,
                "native_fs_hz": SOURCE_FS, "native_length": int(header.sig_len),
                "source_unit": header.units[0], "lead": header.sig_name[0],
                "selected_blocks": len(blocks), "selected_seconds": sum(b.end-b.start for b in blocks)/SOURCE_FS,
                "consensus_annotated_samples": {str(q): sum(i.end-i.start for i in intervals if i.quality == q)
                                                 for q in (0,1,2,3)},
                "accepted_by_class": {str(q): 0 for q in (1,2,3)},
                "nonfinite_windows_excluded": 0
            }
            for b in blocks:
                raw = read_block(rid, b, header)
                for offset in range(0, len(raw), window_samples):
                    window = raw[offset:offset+window_samples]
                    if not np.isfinite(window).all():
                        record_info["nonfinite_windows_excluded"] += 1
                        continue
                    x = resample_window(window)
                    a = b.start+offset
                    rows.append({"index": len(rows), "record_id": rid, "patient_group": f"butqdb:{subject_id(rid)}",
                                 "split": mapping[subject_id(rid)], "source_start": a,
                                 "source_end_exclusive": a+window_samples, "source_fs_hz": SOURCE_FS,
                                 "original_unit": header.units[0], "lead": header.sig_name[0],
                                 "work_fs_hz": WORK_FS, "work_unit": "mV",
                                 "label_source": "BUT_QDB_expert_consensus", "source_quality": b.quality,
                                 "label": b.quality-1})
                    signals.append(x)
                    record_info["accepted_by_class"][str(b.quality)] += 1
            records.append(record_info)
            print(f"  accepted {record_info['accepted_by_class']}; excluded nonfinite {record_info['nonfinite_windows_excluded']}", flush=True)
        if not signals:
            raise ValueError("No usable labelled windows")
        split_summary = summarize_rows(rows)
        if any(not split_summary[s]["windows"] for s in SPLITS):
            raise ValueError("At least one split contains no accepted examples")
        if any(n == 0 for n in split_summary["train"]["class_counts"]):
            raise ValueError("Training split lacks at least one reference class; review annotation coverage")
        data_path = out/"windows.npz"
        np.savez_compressed(data_path, signals=np.stack(signals).astype(np.float32))
        manifest = {
            "status": "passed", "purpose": config["purpose"], "dataset_url": DATASET_URL,
            "citation_doi": "10.13026/kah4-0w24", "license": "CC BY 4.0",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": commit, "packages": versions, "config": config,
            "label_names": list(CLASS_NAMES), "label_version": "butqdb_consensus_h1_v1",
            "split_sha256": split_digest(config),
            "coordinate_convention": "0-based half-open original samples; source CSV 1-based inclusive",
            "sampling_policy": "bounded class-capped homogeneous windows; not prevalence-representative",
            "window_data_sha256": hash_file(data_path), "split_summary": split_summary,
            "record_summary": records, "windows": rows
        }
        write_json(out/"manifest.json", manifest)
        return manifest
    except Exception as exc:
        write_json(out/"prepare_failed.json", {"status": "failed", "git_commit": commit,
                                                 "config": config, "processed_records": records,
                                                 "error": f"{type(exc).__name__}: {exc}"})
        raise


def summarize_rows(rows: list[dict]) -> dict:
    return {s: {"windows": sum(r["split"] == s for r in rows),
                "subjects": sorted({r["patient_group"] for r in rows if r["split"] == s}),
                "class_counts": [sum(r["split"] == s and r["label"] == q for r in rows) for q in range(3)]}
            for s in SPLITS}


def load_dataset(path: Path) -> tuple[np.ndarray, list[dict], dict]:
    """Validate artifact integrity, labels, coordinates, split membership and overlap."""
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "passed" or manifest["label_version"] != "butqdb_consensus_h1_v1":
        raise ValueError("Invalid or incomplete dataset manifest")
    mapping = validate_config(manifest["config"])
    if manifest["split_sha256"] != split_digest(manifest["config"]):
        raise ValueError("Split hash mismatch")
    record_metadata = {r["record_id"]: r for r in manifest["record_summary"]}
    if len(manifest["record_summary"]) != len(RECORDS) or set(record_metadata) != set(RECORDS):
        raise ValueError("Incomplete or duplicate source record inventory")
    if hash_file(path/"windows.npz") != manifest["window_data_sha256"]:
        raise ValueError("Dataset hash mismatch")
    with np.load(path/"windows.npz", allow_pickle=False) as data:
        signals = data["signals"]
    rows = manifest["windows"]
    if signals.shape != (len(rows), 8*WORK_FS) or signals.dtype != np.float32 or not np.isfinite(signals).all():
        raise ValueError("Invalid cached waveform shape, dtype or values")
    intervals = {}
    for i, r in enumerate(rows):
        rid = r["record_id"]
        subject = subject_id(rid)
        if (r["index"] != i or r["split"] != mapping[subject] or r["patient_group"] != f"butqdb:{subject}"
            or r["label"] not in (0,1,2) or r["source_quality"] != r["label"]+1
            or r["label_source"] != "BUT_QDB_expert_consensus" or r["work_fs_hz"] != WORK_FS
            or r["source_fs_hz"] != SOURCE_FS or r["work_unit"] != "mV"):
            raise ValueError("Invalid row index, task label or patient split")
        start, end = r["source_start"], r["source_end_exclusive"]
        meta = record_metadata[rid]
        if (r["original_unit"] != meta["source_unit"] or r["lead"] != meta["lead"]
                or r["split"] != meta["split"] or r["patient_group"] != meta["patient_group"]):
            raise ValueError("Source provenance mismatch")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= meta["native_length"]
                and end-start == 8*SOURCE_FS):
            raise ValueError("Invalid source coordinates")
        intervals.setdefault(rid, []).append((start,end))
    for group in intervals.values():
        group.sort()
        if any(a[1] > b[0] for a,b in zip(group, group[1:])):
            raise ValueError("Overlapping cached source windows")
    summary = summarize_rows(rows)
    if summary != manifest["split_summary"] or any(not summary[s]["windows"] for s in SPLITS):
        raise ValueError("Split summary mismatch or empty split")
    if 0 in summary["train"]["class_counts"]:
        raise ValueError("Training data misses a reference class")
    return signals, rows, manifest
