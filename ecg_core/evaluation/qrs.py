"""Deterministic one-to-one research comparator; not certified EC57 implementation."""
from dataclasses import dataclass
import math
from numbers import Integral
from typing import Iterable
import numpy as np


@dataclass(frozen=True)
class QRSMatch:
    pairs: tuple[tuple[int, int], ...]  # (reference index, predicted index)
    misses: tuple[int, ...]
    false_detections: tuple[int, ...]


def _sort_indices(values: Iterable[int]) -> list[int]:
    result = list(values)
    if any(not isinstance(v, Integral) or v < 0 for v in result):
        raise ValueError("All positions must be nonnegative integer samples")
    return sorted(int(v) for v in result)


def match_beats(reference: Iterable[int], predicted: Iterable[int], fs: float,
                tolerance_ms: float = 150.0) -> QRSMatch:
    """Chronological earliest feasible one-to-one matching; duplicates remain FP.
    This maximizes pair count for the fixed symmetric window, not timing-error optimization.
    """
    if not math.isfinite(fs) or fs <= 0 or not math.isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("Invalid fs or tolerance")
    ref, pred = _sort_indices(reference), _sort_indices(predicted)
    lim = math.floor(fs*tolerance_ms/1000.0 + 1e-9)
    i = j = 0
    pairs, misses, false = [], [], []
    while i < len(ref) and j < len(pred):
        if pred[j] < ref[i]-lim:
            false.append(pred[j]); j += 1
        elif ref[i] < pred[j]-lim:
            misses.append(ref[i]); i += 1
        else:
            pairs.append((ref[i], pred[j])); i += 1; j += 1
    misses.extend(ref[i:]); false.extend(pred[j:])
    return QRSMatch(tuple(pairs), tuple(misses), tuple(false))


def summarize(match: QRSMatch, fs: float) -> dict:
    tp, fp, fn = len(match.pairs), len(match.false_detections), len(match.misses)
    delta = np.array([p-r for r,p in match.pairs], dtype=float)*1000/fs
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "sensitivity": tp/(tp+fn) if tp+fn else None,
        "ppv": tp/(tp+fp) if tp+fp else None,
        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        "timing_mae_ms": float(np.abs(delta).mean()) if tp else None,
        "timing_bias_ms": float(delta.mean()) if tp else None,
    }


def detect_xqrs(signal_mv: np.ndarray, fs: float, start_sample: int = 0) -> np.ndarray:
    from wfdb.processing import xqrs_detect
    x = np.asarray(signal_mv, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("XQRS baseline accepts one finite source lead")
    samples = np.asarray(xqrs_detect(sig=x, fs=fs, verbose=False), dtype=np.int64)
    if np.any(samples < 0) or np.any(samples >= x.size):
        raise RuntimeError("Detector returned out-of-window index")
    return samples+int(start_sample)
