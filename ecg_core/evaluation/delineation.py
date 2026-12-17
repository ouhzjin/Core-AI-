"""Reference-scoped wave candidates and one-to-one IoU matching."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from ecg_core.data.ludb_training import CLASSES


def decode(prob, threshold, min_samples):
    out = []
    for k, wave in enumerate(CLASSES):
        changes = np.diff(np.r_[False, prob[k] >= threshold, False].astype(np.int8))
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if b-a < min_samples:
                continue
            p = a + int(np.argmax(prob[k+3, a:b]))
            out.append(dict(wave=wave, onset_sample=int(a), peak_sample=int(p),
                            offset_sample=int(b-1), end_sample_exclusive=int(b),
                            segment_score=float(prob[k, a:b].mean()), peak_score=float(prob[k+3, p]),
                            requires_review=True, auto_confirm_allowed=False))
    return sorted(out, key=lambda r: (r["onset_sample"], r["wave"]))


def match(ref, pred, threshold):
    if not ref or not pred:
        return []
    overlap = np.zeros((len(ref), len(pred)))
    for i, r in enumerate(ref):
        a, b = r["onset_sample"], r["end_sample_exclusive"]
        for j, p in enumerate(pred):
            c, d = p["onset_sample"], p["end_sample_exclusive"]
            overlap[i, j] = max(0, min(b, d)-max(a, c)) / (max(b, d)-min(a, c))
    valid = overlap >= threshold
    # A valid extra match always outranks all possible IoU improvements.
    score = np.where(valid, min(len(ref), len(pred)) + 1 + overlap, 0)
    rows, cols = linear_sum_assignment(-score)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]


def empty():
    return dict(tp=0, fp=0, fn=0, references=0, unassessed_predictions=0,
                supervised_samples=0, sample_tp=0, sample_fp=0, sample_fn=0,
                errors={k: [] for k in ("onset", "peak", "offset", "duration")})


def summarize(raw):
    def divide(n, d):
        return n/d if d else None
    tp, fp, fn = (raw[k] for k in ("tp", "fp", "fn"))
    err = raw["errors"]
    return {**{k: v for k, v in raw.items() if k != "errors"},
            "precision": divide(tp, tp+fp), "recall": divide(tp, tp+fn),
            "f1": divide(2*tp, 2*tp+fp+fn),
            "sample_iou": divide(raw["sample_tp"], raw["sample_tp"]+raw["sample_fp"]+raw["sample_fn"]),
            "landmark_error_ms": {k: {"mae": float(np.mean(np.abs(v))) if v else None,
                                      "bias": float(np.mean(v)) if v else None,
                                      "n": len(v)} for k, v in err.items()}}


def add(dst, src):
    for k in dst:
        if k == "errors":
            for field in dst[k]:
                dst[k][field].extend(src[k][field])
        else:
            dst[k] += src[k]


def evaluate(records, targets, masks, probs, threshold, cfg, include_details=False):
    candidates = [decode(prob, threshold, cfg["min_candidate_samples"]) for prob in probs]
    return evaluate_candidates(records, targets, masks, candidates, cfg, include_details)


def evaluate_candidates(records, targets, masks, candidate_rows, cfg, include_details=False):
    """The same frozen reference scope for comparing different decoders."""
    totals = {w: empty() for w in CLASSES}
    details = []
    fs = cfg["source_fs_hz"]
    for r, y, mask, waves in zip(records, targets, masks, candidate_rows, strict=True):
        candidates = [dict(w) for w in waves]
        per_class = {}
        for k, w in enumerate(CLASSES):
            ref = [v for v in r["waves"] if v["wave"] == w]
            pred = [v for v in candidates if v["wave"] == w]
            scope = mask[k].astype(bool)
            for p in pred:
                p["assessment_scope"] = ("reference_scoped" if scope[p["onset_sample"]:p["end_sample_exclusive"]].any()
                                         else "unassessed_unknown")
            assessed = [v for v in pred if v["assessment_scope"] == "reference_scoped"]
            pairs = match(ref, assessed, cfg["match_iou"])
            raw = empty()
            raw.update(tp=len(pairs), fp=len(assessed)-len(pairs), fn=len(ref)-len(pairs),
                       references=len(ref), unassessed_predictions=len(pred)-len(assessed),
                       supervised_samples=int(scope.sum()))
            predicted = np.zeros_like(scope)
            for p in pred:
                predicted[p["onset_sample"]:p["end_sample_exclusive"]] = True
            positive = y[k].astype(bool)
            raw.update(sample_tp=int((scope & predicted & positive).sum()),
                       sample_fp=int((scope & predicted & ~positive).sum()),
                       sample_fn=int((scope & ~predicted & positive).sum()))
            for i, j in pairs:
                a, b = ref[i], assessed[j]
                for field in ("onset", "peak", "offset"):
                    raw["errors"][field].append((b[field+"_sample"]-a[field+"_sample"])*1000/fs)
                raw["errors"]["duration"].append(((b["offset_sample"]-b["onset_sample"])
                                                   -(a["offset_sample"]-a["onset_sample"]))*1000/fs)
            add(totals[w], raw)
            per_class[w] = summarize(raw)
        if include_details:
            details.append(dict(record_id=r["record_id"], candidates=candidates, per_class=per_class))
    micro = empty()
    for v in totals.values():
        add(micro, v)
    scores = {k: summarize(v) for k, v in totals.items()}
    f1 = [v["f1"] for v in scores.values() if v["f1"] is not None]
    return dict(per_class=scores, micro=summarize(micro), macro_f1=float(np.mean(f1)) if f1 else None,
                records=len(records)), details


def select_threshold(reports):
    # Only validation reports are passed in; prefer the closest-to-0.5 tie.
    if not reports or any(r["macro_f1"] is None for r in reports):
        raise ValueError("Missing validation F1")
    return max(reports, key=lambda r: (r["macro_f1"], -abs(r["threshold"]-.5), -r["threshold"]))["threshold"]
