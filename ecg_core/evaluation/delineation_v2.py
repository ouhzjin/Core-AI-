"""H3 cycle-aware training scopes and signal-only structural decoder."""
from bisect import bisect_left, bisect_right

import numpy as np

from ecg_core.data.ludb_training import CLASSES, make_targets, normalized
from ecg_core.evaluation.delineation import decode, evaluate_candidates
from ecg_core.evaluation.intervals import associate, evaluate_record, blank, add, summarize
from ecg_core.evaluation.qrs import match_beats


def cycle_targets(record, length, radius):
    """Add cross-class bounded background proxies only inside complete P-QRS-T triples."""
    y, mask = make_targets(record, length, radius)
    waves = record["waves"]
    for a, b, c in zip(waves, waves[1:], waves[2:]):
        if (a["wave"], b["wave"], c["wave"]) == CLASSES:
            mask[:, a["onset_sample"]:c["end_sample_exclusive"]] = 1
    return y, mask


def input_channels(signal, anchors, radius=12):
    """Signal-only features. Anchor stencil never uses source annotations."""
    x = np.asarray(signal, dtype=np.float32)
    a = np.asarray(anchors, dtype=np.int64)
    if (x.ndim != 1 or not np.isfinite(x).all() or a.ndim != 1 or np.any(a < 0)
            or np.any(a >= len(x)) or np.any(np.diff(a) <= 0)):
        raise ValueError("Invalid observed anchors or signal")
    hint = np.zeros(len(x), dtype=np.float32)
    for p in a:
        lo, hi = max(0, p-radius), min(len(x), p+radius+1)
        hint[lo:hi] = np.maximum(hint[lo:hi], 1 - np.abs(np.arange(lo, hi)-p)/(radius+1))
    return np.stack([normalized(x), hint])


def decode_structured(candidates, anchors, fs, tolerance_ms):
    """Observed-anchor gated QRS, at most one P/T per bounded gap.

    Match peaks to signal-only XQRS anchors, do not synthesize missing waves.
    Rank candidates by uncalibrated span/peak score, ties stable. Drop conflicting
    T/P order; never bridge an unmatched observed anchor.
    """
    anchors = [int(a) for a in anchors]
    if anchors != sorted(set(anchors)):
        raise ValueError("Anchor order invalid")
    qrs = sorted((w for w in candidates if w["wave"] == "QRS"), key=lambda w:w["peak_sample"])
    q_by_peak = {w["peak_sample"]:w for w in qrs}
    if len(qrs) != len(q_by_peak):
        raise ValueError("Duplicate QRS candidate peak")
    pairs = match_beats(anchors, list(q_by_peak), fs, tolerance_ms).pairs
    linked = {a:q_by_peak[p] for a,p in pairs}
    selected = list(linked.values())
    counts = dict(anchors=len(anchors), matched_qrs=len(selected), raw_qrs=len(qrs),
                  bounded_gaps=0, order_conflicts=0, selected_p=0, selected_t=0)
    by_class = {}
    for name in ("P","T"):
        items=sorted((w for w in candidates if w["wave"]==name),key=lambda w:w["onset_sample"])
        by_class[name]=(items,[w["onset_sample"] for w in items])
    for a,b in zip(anchors,anchors[1:]):
        if a not in linked or b not in linked:continue
        left,right=linked[a]["offset_sample"],linked[b]["onset_sample"]
        if left>=right:continue
        counts["bounded_gaps"]+=1
        best={}
        for name in ("P","T"):
            items,starts=by_class[name]
            pool=[w for w in items[bisect_right(starts,left):bisect_left(starts,right)]
                  if w["offset_sample"]<right]
            if pool:
                best[name]=max(pool,key=lambda w:(w["segment_score"]*w["peak_score"],
                                                w["segment_score"],-w["onset_sample"]))
        if "P" in best and "T" in best and best["T"]["offset_sample"]>=best["P"]["onset_sample"]:
            counts["order_conflicts"]+=1
            continue
        for name,w in best.items():
            selected.append(w);counts["selected_"+name.lower()]+=1
    return sorted(selected,key=lambda w:(w["onset_sample"],w["wave"])),counts


def decode_record(probs, anchors, threshold, mode, cfg):
    raw = decode(probs, threshold, cfg["min_candidate_samples"])
    if mode=="raw":return raw,dict(raw_candidates=len(raw))
    if mode!="structured":raise ValueError("Unknown decoder")
    selected,counts=decode_structured(raw,anchors,cfg["source_fs_hz"],cfg["anchor_tolerance_ms"])
    return selected,dict(raw_candidates=len(raw),**counts)


def evaluate_rows(sub, candidates, cfg):
    """Shared v1 masks for fair comparison, plus conditional interval coverage."""
    w, rows=evaluate_candidates(sub["records"],sub["y"],sub["mask"],candidates,cfg,True)
    total=blank();interval_rows=[]
    for r,waves in zip(sub["records"],candidates,strict=True):
        measures=associate(waves,cfg["source_samples"],cfg["source_fs_hz"])
        raw=evaluate_record(r["waves"],waves,measures,cfg["source_samples"],
                            cfg["source_fs_hz"],cfg["match_iou"])
        add(total,raw)
        interval_rows.append(dict(record_id=r["record_id"],measurements=measures,report=summarize(raw)))
    return dict(waves=w,intervals=summarize(total)),dict(waves=rows,intervals=interval_rows)


def rank_report(report):
    """Frozen engineering model-choice objective, not clinical acceptance.

    Equal weight for macro wave F1 and correct-link PR/QT reference coverage.
    Missing reference denominators fail closed.
    """
    i=report["intervals"]
    values=(report["waves"]["macro_f1"],i["PR"]["reference_correct_coverage"],i["QT"]["reference_correct_coverage"])
    if any(v is None for v in values):raise ValueError("Missing validation denominator")
    return .5*values[0]+.25*values[1]+.25*values[2]


def choose_trial(trials):
    if not trials:raise ValueError("Empty trial table")
    return max(trials,key=lambda t:(t["objective"],t["wave_macro_f1"],
                                    -abs(t["threshold"]-.5),-t["threshold"],-t["order"]))
