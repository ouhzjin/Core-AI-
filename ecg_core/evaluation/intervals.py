"""Review-only geometric interval candidates; no clinical cutoffs or reference-conditioned association."""
from collections import Counter
from statistics import mean, median

from ecg_core.evaluation.delineation import match

MEASURES = ("PR", "QRS", "QT")
FIELDS = ("wave", "onset_sample", "peak_sample", "offset_sample", "end_sample_exclusive")


def validate_waves(waves, length):
    for w in waves:
        if w["wave"] not in ("P", "QRS", "T"):
            raise ValueError("Unsupported wave")
        a, p, b, e = (w[k] for k in FIELDS[1:])
        if (any(type(v) is not int for v in (a, p, b, e))
                or not 0 <= a <= p <= b < length or a == b or e != b+1):
            raise ValueError("Invalid wave coordinate")


def overlap(a, b):
    return a["onset_sample"] <= b["offset_sample"] and b["onset_sample"] <= a["offset_sample"]


def at_edge(w, length):
    return w["onset_sample"] == 0 or w["offset_sample"] == length-1


def unavailable(reason):
    return dict(state="unavailable", reason=reason, value_ms=None, start_sample=None, end_sample=None,
                linked_wave_id=None)


def measured(start, end, fs, linked=None):
    if end <= start:
        return unavailable("invalid_order")
    return dict(state="candidate", reason=None, start_sample=start, end_sample=end,
                value_ms=(end-start)*1000/fs, linked_wave_id=linked)


def associate(candidates, length, fs):
    """Uses only predicted native wave coordinates. No evaluation scope or reference field."""
    validate_waves(candidates, length)
    waves = [{**{k: w[k] for k in FIELDS}, "wave_id": i} for i, w in enumerate(candidates)]
    waves.sort(key=lambda w: (w["onset_sample"], w["wave"], w["wave_id"]))
    qrs = [w for w in waves if w["wave"] == "QRS"]
    out = []
    for i, q in enumerate(qrs):
        qa, qb = q["onset_sample"], q["offset_sample"]
        measures = {}
        # Reject ambiguous or edge-clipped anchors for every measurement.
        invalid = ("anchor_at_record_edge" if at_edge(q, length) else
                   "anchor_overlaps_qrs" if any(overlap(q, w) for w in qrs if w is not q) else
                   "anchor_overlaps_other_wave" if any(overlap(q, w) for w in waves if w["wave"] != "QRS") else None)
        if invalid:
            measures = {m: unavailable(invalid) for m in MEASURES}
        else:
            measures["QRS"] = measured(qa, qb, fs)
            for m, name, other in (("PR", "P", qrs[i-1] if i else None),
                                   ("QT", "T", qrs[i+1] if i+1 < len(qrs) else None)):
                if other is None:
                    measures[m] = unavailable("unbounded_inter_qrs_gap")
                    continue
                left, right = (other["offset_sample"], qa) if m == "PR" else (qb, other["onset_sample"])
                if left >= right or at_edge(other, length) or any(
                        overlap(other, w) for w in qrs if w is not other):
                    measures[m] = unavailable("ambiguous_gap_boundary")
                    continue
                # Include intersecting target waves so boundary-crossing predictions cause rejection.
                region = [w for w in waves if w["wave"] == name and
                          w["onset_sample"] < right and w["offset_sample"] > left]
                if len(region) != 1:
                    measures[m] = unavailable("no_linked_wave" if not region else "multiple_linked_waves")
                    continue
                w = region[0]
                if not left < w["onset_sample"] <= w["offset_sample"] < right or at_edge(w, length):
                    measures[m] = unavailable("linked_wave_crosses_gap")
                    continue
                # If the same inter-anchor gap includes the other wave class, require T then P
                # and no overlap. An absent other class is not an inferred negative.
                other_name = "T" if name == "P" else "P"
                peers = [v for v in waves if v["wave"] == other_name and
                         v["onset_sample"] < right and v["offset_sample"] > left]
                if any((v["offset_sample"] >= w["onset_sample"] if name == "P"
                        else w["offset_sample"] >= v["onset_sample"]) for v in peers):
                    measures[m] = unavailable("conflicting_wave_order")
                    continue
                measures[m] = (measured(w["onset_sample"], qa, fs, w["wave_id"]) if m == "PR"
                               else measured(qa, w["offset_sample"], fs, w["wave_id"]))
        out.append(dict(qrs_wave_id=q["wave_id"], qrs_onset_sample=qa, qrs_peak_sample=q["peak_sample"],
                        qrs_offset_sample=qb, measurements=measures,
                        requires_review=True, auto_confirm_allowed=False))
    return out


def reference_intervals(waves, length, fs):
    """Manual adjacent waves only. Missing or edge-clipped reference interval is unknown."""
    validate_waves(waves, length)
    out = []
    for i, q in enumerate(waves):
        if q["wave"] != "QRS":
            continue
        qa, qb = q["onset_sample"], q["offset_sample"]
        row = {"qrs_wave_id": i, "measurements": {}}
        r = row["measurements"]
        if at_edge(q, length):
            r.update({k: unavailable("reference_at_edge") for k in MEASURES})
        else:
            r["QRS"] = measured(qa, qb, fs)
            for m, j, name in (("PR", i-1, "P"), ("QT", i+1, "T")):
                if (not 0 <= j < len(waves) or waves[j]["wave"] != name
                        or at_edge(waves[j], length) or overlap(q, waves[j])):
                    r[m] = unavailable("reference_link_unknown")
                else:
                    w = waves[j]
                    r[m] = (measured(w["onset_sample"], qa, fs, j) if m == "PR"
                            else measured(qa, w["offset_sample"], fs, j))
        out.append(row)
    return out


def blank():
    return {m: dict(reference_available=0, predicted_qrs=0, emitted=0, reference_qrs_unmatched=0,
                    matched_anchor_unavailable=0, matched_anchor_wrong_link=0, correct_link=0,
                    emitted_unmatched_anchor=0, emitted_unknown_reference=0, errors_ms=[],
                    rejection_reasons=Counter()) for m in MEASURES}


def evaluate_record(ref_waves, pred_waves, predicted, length, fs, iou):
    refs = reference_intervals(ref_waves, length, fs)
    rp = [ref_waves[r["qrs_wave_id"]] for r in refs]
    pp = [pred_waves[p["qrs_wave_id"]] for p in predicted]
    pairs = match(rp, pp, iou)
    rmap = dict(pairs)
    pmap = {j: i for i, j in pairs}
    values = blank()
    for m in MEASURES:
        v = values[m]
        for j, p in enumerate(predicted):
            v["predicted_qrs"] += 1
            pm = p["measurements"][m]
            if pm["state"] != "candidate":
                v["rejection_reasons"][pm["reason"]] += 1
                continue
            v["emitted"] += 1
            if j not in pmap:
                v["emitted_unmatched_anchor"] += 1
            elif refs[pmap[j]]["measurements"][m]["state"] != "candidate":
                v["emitted_unknown_reference"] += 1
        for i, r in enumerate(refs):
            rm = r["measurements"][m]
            if rm["state"] != "candidate":
                continue
            v["reference_available"] += 1
            if i not in rmap:
                v["reference_qrs_unmatched"] += 1
                continue
            pm = predicted[rmap[i]]["measurements"][m]
            if pm["state"] != "candidate":
                v["matched_anchor_unavailable"] += 1
                continue
            if m != "QRS" and not match([ref_waves[rm["linked_wave_id"]]],
                                        [pred_waves[pm["linked_wave_id"]]], iou):
                v["matched_anchor_wrong_link"] += 1
                continue
            v["correct_link"] += 1
            v["errors_ms"].append(pm["value_ms"]-rm["value_ms"])
    return values


def add(dst, src):
    for m in MEASURES:
        for k in dst[m]:
            if k == "errors_ms":
                dst[m][k].extend(src[m][k])
            elif k == "rejection_reasons":
                dst[m][k].update(src[m][k])
            else:
                dst[m][k] += src[m][k]


def summarize(values):
    out = {}
    for m, v in values.items():
        ref = v["reference_available"]
        correct = v["correct_link"]
        n = v["predicted_qrs"]
        emit = v["emitted"]
        err = v["errors_ms"]
        if (ref != correct+v["reference_qrs_unmatched"]+v["matched_anchor_unavailable"]+v["matched_anchor_wrong_link"]
                or emit != correct+v["matched_anchor_wrong_link"]+v["emitted_unmatched_anchor"]+v["emitted_unknown_reference"]
                or n != emit+sum(v["rejection_reasons"].values()) or correct != len(err)):
            raise ValueError("Interval accounting mismatch")
        out[m] = {**{k: dict(x) if k == "rejection_reasons" else x for k, x in v.items() if k != "errors_ms"},
                  "reference_correct_coverage": correct/ref if ref else None,
                  "candidate_emission_rate": emit/n if n else None,
                  "conditional_mae_ms": mean(map(abs, err)) if err else None,
                  "conditional_median_absolute_error_ms": median(map(abs, err)) if err else None,
                  "conditional_bias_ms": mean(err) if err else None}
    return out
