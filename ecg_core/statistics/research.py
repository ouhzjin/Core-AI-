"""Statistics on frozen observed results; no clinical measurements or inference."""
from collections import Counter
from math import isfinite

CLASSES = ("N", "S", "V", "F", "P", "U")
POLICY = "score_and_agreement"


def ratio(n, d):
    if not 0 <= n <= d:
        raise ValueError("Invalid fraction")
    return {"numerator": n, "denominator": d, "value": n / d if d else None}


def partition_scope(start, end, valid):
    """Partition retrospective source mask into explicit included/excluded intervals."""
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("Invalid record range")
    intervals = []
    cursor = start
    for a, b in valid:
        if type(a) is not int or type(b) is not int or not cursor <= a < b <= end:
            raise ValueError("Invalid included interval")
        if cursor < a:
            intervals.append(dict(start_sample=cursor, end_sample=a, state="reference_scope_excluded"))
        intervals.append(dict(start_sample=a, end_sample=b, state="reference_scope_included"))
        cursor = b
    if cursor < end:
        intervals.append(dict(start_sample=cursor, end_sample=end, state="reference_scope_excluded"))
    return intervals


def verify_partition(intervals, start, end, allowed, field="state"):
    cursor = start
    for r in intervals:
        a, b = r["start_sample"], r["end_sample"]
        if type(a) is not int or type(b) is not int or a != cursor or not a < b <= end or r[field] not in allowed:
            raise ValueError("Interval partition is invalid")
        cursor = b
    if cursor != end:
        raise ValueError("Interval partition has gap")


def in_segment(sample, segments):
    return next((i for i, (a,b) in enumerate(segments) if a <= sample < b), None)


def beat_statistics(beats, events, segments, start, end, fs, rr_min, rr_max, trend_s):
    """All RR are observed adjacent-center proxies, never NN/HRV or clinical HR."""
    if fs <= 0 or not 0 < rr_min <= rr_max or trend_s <= 0:
        raise ValueError("Invalid RR configuration")
    samples = [b["source_sample"] for b in beats]
    if any(type(p) is not int or not start <= p < end for p in samples) or samples != sorted(set(samples)):
        raise ValueError("Unsorted, duplicate or out-of-bounds beat")
    by_id = {b["beat_id"]: b for b in beats}
    if len(by_id) != len(beats):
        raise ValueError("Duplicate beat id")
    classes = Counter(); gate_classes = Counter(); states = Counter()
    for b in beats:
        scope = in_segment(b["source_sample"], segments) is not None
        if b["in_scope"] != scope or (b["available"] and (not scope or b["predicted_class"] not in CLASSES)):
            raise ValueError("Beat state contradicts source scope")
        if not b["available"] and b["predicted_class"] is not None:
            raise ValueError("Missing class must remain null")
        passed = b["policies"][POLICY]["passes_research_gate"]
        if passed and not b["available"]:
            raise ValueError("Unavailable beat passed gate")
        states["passed" if passed else "excluded_scope" if not scope else "unavailable_class" if not b["available"] else "referred_class"] += 1
        if b["available"]:
            classes[b["predicted_class"]] += 1
        if passed:
            gate_classes[b["predicted_class"]] += 1
    class_total = sum(classes.values()); passed_total = sum(gate_classes.values())
    in_scope = len(beats)-states["excluded_scope"]
    members=set(); by_kind=Counter(); flagged=0
    ids=set()
    for e in events:
        if e["event_id"] in ids or not e["member_beat_ids"] or len(e["member_beat_ids"]) != len(set(e["member_beat_ids"])):
            raise ValueError("Invalid event or duplicate members")
        ids.add(e["event_id"])
        if any(k not in by_id for k in e["member_beat_ids"]):
            raise ValueError("Dangling pattern member")
        coords=[by_id[k]["source_sample"] for k in e["member_beat_ids"]]
        if coords != sorted(coords) or (e["start_sample"],e["end_sample"]) != (coords[0],coords[-1]+1):
            raise ValueError("Pattern member geometry mismatch")
        members.update(e["member_beat_ids"]);by_kind[e["kind"]]+=1;flagged+=bool(e["review_reasons"])
    # Never skip rejected/masked centers to manufacture a longer RR.
    pair_counts=Counter(); pairs=[]; gated=[]
    def rr_summary(items):
        dt=[b-a for a,b in items]
        return dict(pair_count=len(dt), rr_sum_samples=sum(dt),
                    rr_mean_ms=1000*sum(dt)/len(dt)/fs if dt else None,
                    mean_rate_bpm=60*fs*len(dt)/sum(dt) if dt else None,
                    min_observed_pair_rate_bpm=60*fs/max(dt) if dt else None,
                    max_observed_pair_rate_bpm=60*fs/min(dt) if dt else None)
    for a,b in zip(beats,beats[1:]):
        pa,pb=a["source_sample"],b["source_sample"]
        s=in_segment(pa,segments)
        if s is None or s != in_segment(pb,segments):
            pair_counts["scope_break"]+=1
        elif not rr_min*fs <= pb-pa <= rr_max*fs:
            pair_counts["outside_configured_rr_range"]+=1
        else:
            pairs.append((pa,pb));pair_counts["included"]+=1
            if all(r["policies"][POLICY]["passes_research_gate"] for r in (a,b)):
                gated.append((pa,pb))
    trend=[]
    width=trend_s*fs
    for a in range(start,end,width):
        b=min(a+width,end)
        # A pair is attributed only when both centers are in the same trend bin.
        trend.append(dict(start_sample=a,end_sample=b,
                          all_observed=rr_summary([(x,y) for x,y in pairs if a<=x<y<b]),
                          gated_adjacent=rr_summary([(x,y) for x,y in gated if a<=x<y<b])))
    return dict(source_samples=end-start, source_scope_included_samples=sum(b-a for a,b in segments),
                source_scope_excluded_samples=end-start-sum(b-a for a,b in segments),
                observed_centers=len(beats), state_counts={k:states[k] for k in
                    ("passed","excluded_scope","unavailable_class","referred_class")},
                class_available=class_total, class_counts={k:classes[k] for k in CLASSES},
                gate_class_counts={k:gate_classes[k] for k in CLASSES},
                gate_coverage=ratio(passed_total,in_scope),
                coarse_S_fraction_available=ratio(classes["S"],class_total),
                coarse_V_fraction_available=ratio(classes["V"],class_total),
                coarse_S_fraction_gated=ratio(gate_classes["S"],passed_total),
                coarse_V_fraction_gated=ratio(gate_classes["V"],passed_total),
                pattern_candidates=len(events), pattern_counts=dict(sorted(by_kind.items())),
                pattern_unique_member_beats=len(members), pattern_extra_review_flags=flagged,
                rr_adjacent_pairs=max(len(beats)-1,0), rr_exclusion_counts=dict(pair_counts),
                rr_observed=rr_summary(pairs), rr_gated_adjacent=rr_summary(gated), trend=trend)


def rhythm_statistics(tiles, events, start, end, fs):
    verify_partition(tiles,start,end,{"candidate","no_candidate","unavailable"})
    counts=Counter()
    byid={}
    for t in tiles:
        if t["tile_id"] in byid:
            raise ValueError("Duplicate tile id")
        byid[t["tile_id"]]=t
        p=t["raw_score"]
        if (p is None) != (t["state"]=="unavailable") or (p is not None and (not isfinite(p) or not 0<=p<=1)):
            raise ValueError("Tile score/state mismatch")
        counts[t["state"]]+=t["end_sample"]-t["start_sample"]
    members=[]; ids=set(); flags=0; censored=0
    for e in events:
        keys=e["tile_ids"]
        if e["event_id"] in ids or not keys or any(k not in byid for k in keys):
            raise ValueError("Invalid rhythm event IDs")
        ids.add(e["event_id"])
        parts=[byid[k] for k in keys]
        verify_partition(parts,e["start_sample"],e["end_sample"],{"candidate"})
        members.extend(keys);flags+=bool(e["review_reasons"])
        censored+=bool(e["onset_censored"] or e["offset_censored"])
    expected={t["tile_id"] for t in tiles if t["state"]=="candidate"}
    if len(members)!=len(set(members)) or set(members)!=expected:
        raise ValueError("Events must cover each candidate tile exactly once")
    total=end-start; available=counts["candidate"]+counts["no_candidate"]
    return dict(source_samples=total, candidate_samples=counts["candidate"],
                no_candidate_samples=counts["no_candidate"], unavailable_samples=counts["unavailable"],
                method_available_samples=available, candidate_fraction_available=ratio(counts["candidate"],available),
                candidate_fraction_observed=ratio(counts["candidate"],total),
                event_candidates=len(events), extra_review_flags=flags,censored_candidates=censored,
                source_seconds=total/fs,candidate_seconds=counts["candidate"]/fs,
                unavailable_seconds=counts["unavailable"]/fs)
