"""Signal-only QRS candidate consolidation. Retain all disputed evidence for review."""
from bisect import bisect_left, bisect_right
import math
from collections import Counter

from ecg_core.evaluation.qrs import match_beats, summarize


def guard(candidates, anchors, fs, tolerance_ms, rescue_score=None):
    """Select at most one raw QRS per observed anchor; preserve P/T unchanged.

    Nearest feasible pair first, then score and stable index. Optional rescue of
    high-score unmatched candidates outside all anchor neighborhoods AND outside
    the fixed duplicate radius of already selected QRS. Never synthesize a QRS.
    """
    anchors = [int(a) for a in anchors]
    if anchors != sorted(set(anchors)) or any(a < 0 for a in anchors):
        raise ValueError("Invalid observed anchors")
    if not math.isfinite(fs) or fs <= 0 or tolerance_ms <= 0:
        raise ValueError("Invalid guard sampling rate or tolerance")
    if rescue_score is not None and not 0 <= rescue_score <= 1:
        raise ValueError("Invalid rescue score")
    radius = math.floor(fs * tolerance_ms / 1000)
    dup_radius = math.floor(fs * 60 / 1000)
    qrs = [i for i, w in enumerate(candidates) if w["wave"] == "QRS"]
    scores = {}
    edges = []
    near = set()
    for i in qrs:
        w = candidates[i]; p = w["peak_sample"]
        x, y = w["segment_score"], w["peak_score"]
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Invalid uncalibrated candidate score")
        scores[i] = x * y
        for j in range(bisect_left(anchors, p-radius), bisect_right(anchors, p+radius)):
            near.add(i)
            edges.append((abs(p-anchors[j]), -scores[i], i, j))
    used = set()
    chosen = {}
    for _, _, i, j in sorted(edges):
        if i not in chosen and j not in used:
            chosen[i] = dict(reason="observed_anchor_pair", observed_anchor_sample=anchors[j])
            used.add(j)
    # Use a sorted peak set and bisect, avoiding quadratic long-record scans.
    # Rescues are ordered by sample; within a duplicate neighborhood the first
    # eligible isolated candidate wins. All remaining candidates are archived.
    peaks = sorted(candidates[i]["peak_sample"] for i in chosen)
    rescued = []
    if rescue_score is not None:
        for i in sorted(qrs, key=lambda i:(candidates[i]["peak_sample"], i)):
            if i in chosen or i in near or scores[i] < rescue_score:
                continue
            p = candidates[i]["peak_sample"]
            k = bisect_left(peaks, p)
            if ((k > 0 and p-peaks[k-1] <= dup_radius) or
                (k < len(peaks) and peaks[k]-p <= dup_radius) or
                (rescued and p-rescued[-1] <= dup_radius)):
                continue
            chosen[i] = dict(reason="isolated_high_score_review", observed_anchor_sample=None)
            rescued.append(p)
    primary, dispositions = [], []
    for i, w in enumerate(candidates):
        if w["wave"] != "QRS":
            primary.append(w)
            continue
        d = chosen.get(i)
        if d is not None:
            primary.append(w)
        else:
            d = dict(reason="competing_anchor_candidate" if i in near else "unresolved_no_anchor",
                     observed_anchor_sample=None)
        dispositions.append(dict(candidate_index=i, peak_sample=w["peak_sample"], in_primary=i in chosen,
                                 **d, requires_review=True, auto_confirm_allowed=False))
    if len(dispositions) != len(qrs) or len(chosen) + sum(not x["in_primary"] for x in dispositions) != len(qrs):
        raise ValueError("Candidate accounting failed")
    return primary, dict(raw_qrs=len(qrs), primary_qrs=len(chosen), review_only_qrs=len(qrs)-len(chosen),
                         observed_anchors=len(anchors), unmatched_observed_anchors=[a for j,a in enumerate(anchors) if j not in used],
                         dispositions=dispositions,
                         reasons=dict(Counter(d["reason"] for d in dispositions)))


def native_sample(work_sample, native_fs, native_length, work_fs=500):
    """Exact positive rational half-up mapping, clamped to source extent."""
    if work_sample < 0 or native_fs <= 0 or work_fs <= 0 or native_length <= 0:
        raise ValueError("Invalid mapping")
    return min(native_length-1, (2*int(work_sample)*native_fs + work_fs)//(2*work_fs))


def dense_scores(reference, methods, fs, tolerances):
    return {name: {str(t): summarize(match_beats(reference, centers, fs, t), fs)
                   for t in tolerances} for name,centers in methods.items()}


def pool_scores(rows):
    """Micro totals and TP-weighted conditional timing; no patient-level claim."""
    tp=sum(r["tp"] for r in rows);fp=sum(r["fp"] for r in rows);fn=sum(r["fn"] for r in rows)
    return dict(tp=tp,fp=fp,fn=fn,sensitivity=tp/(tp+fn) if tp+fn else None,
                ppv=tp/(tp+fp) if tp+fp else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                timing_mae_ms=sum(r["tp"]*(r["timing_mae_ms"] or 0) for r in rows)/tp if tp else None,
                timing_bias_ms=sum(r["tp"]*(r["timing_bias_ms"] or 0) for r in rows)/tp if tp else None)
