"""Bounded public MIT-BIH reader, with no private-data upload or caching."""
from collections import Counter
import math
import numpy as np
from .contracts import BeatAnnotation, RecordingWindow, to_mv
from .labels import map_mitdb_symbol, mitdb_patient_group

PN_DIR = "mitdb/1.0.0"


def load_mitdb_window(record_id: str, seconds: float = 300, lead_index: int = 0,
                      start_sample: int = 0) -> RecordingWindow:
    import wfdb
    if not (record_id.isdigit() and len(record_id) == 3):
        raise ValueError("Expected a three-digit public MIT-BIH record ID")
    if not math.isfinite(seconds) or seconds <= 0 or start_sample < 0:
        raise ValueError("Invalid window length or offset")
    header = wfdb.rdheader(record_id, pn_dir=PN_DIR)
    if not 0 <= lead_index < header.n_sig:
        raise ValueError("Lead not available")
    stop = min(header.sig_len, start_sample+max(1, round(seconds*header.fs)))
    if stop <= start_sample:
        raise ValueError("Empty source window")
    record = wfdb.rdrecord(record_id, pn_dir=PN_DIR, sampfrom=start_sample,
                           sampto=stop, channels=[lead_index], physical=True)
    # Explicit half-open filter below avoids differing annotation API bound conventions.
    ann = wfdb.rdann(record_id, "atr", pn_dir=PN_DIR, sampfrom=start_sample,
                     sampto=stop, shift_samps=False)
    beats, ignored = [], Counter()
    for sample, symbol in zip(ann.sample, ann.symbol):
        sample = int(sample)
        if not start_sample <= sample < stop:
            continue
        label = map_mitdb_symbol(symbol)
        if label is None:
            ignored[symbol] += 1
        else:
            beats.append(BeatAnnotation(sample, symbol, label))
    raw_unit = record.units[0]
    values = to_mv(record.p_signal[:, 0], raw_unit)[None, :]
    if values.shape[1] != stop-start_sample:
        raise RuntimeError("Unexpected number of samples from source")
    return RecordingWindow("mitdb", "1.0.0", record_id, mitdb_patient_group(record_id),
                           float(record.fs), start_sample, values, tuple(record.sig_name),
                           (raw_unit,), tuple(beats), dict(ignored))
