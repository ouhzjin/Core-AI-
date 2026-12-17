import copy
import json
import unittest
from pathlib import Path

from ecg_core.statistics.research import (
    ratio, partition_scope, verify_partition, beat_statistics, rhythm_statistics,
)
from ecg_core.evaluation.statistics_pilot import beat_projection, aggregate_bundle


def beat(p,passed=True,scope=True,available=True,c="N"):
    return dict(source_sample=p,beat_id=f"b{p}",in_scope=scope,available=available,
                predicted_class=c if available else None,
                policies={"score_and_agreement":{"passes_research_gate":passed}})


def event(keys,a,b):
    return dict(event_id=f"e{a}-{b}",member_beat_ids=keys,start_sample=a,end_sample=b,
                kind="V_PAIR",review_reasons=[])


def stats(beats,events=(),segments=((0,100),)):
    return beat_statistics(beats,list(events),segments,0,100,10,.2,3,5)


def tile(i,state,score):
    return dict(tile_id=f"t{i}",start_sample=10*i,end_sample=10*(i+1),state=state,raw_score=score)


class ResearchStatistics(unittest.TestCase):
    def test_fraction_no_denominator(self):
        self.assertEqual(ratio(0,0),{"numerator":0,"denominator":0,"value":None})
        with self.assertRaises(ValueError):ratio(2,1)

    def test_scope_partition_and_masked_time(self):
        p=partition_scope(0,100,[[10,30],[40,90]])
        self.assertEqual(sum(r["end_sample"]-r["start_sample"] for r in p if r["state"]=="reference_scope_excluded"),30)
        verify_partition(p,0,100,{"reference_scope_excluded","reference_scope_included"})

    def test_overlap_and_gap_fail(self):
        with self.assertRaises(ValueError): partition_scope(0,100,[[10,30],[20,90]])
        with self.assertRaises(ValueError):verify_partition([tile(0,"candidate",.8),tile(2,"candidate",.8)],0,30,{"candidate"})

    def test_states_and_denominator(self):
        r=stats([beat(5,False,False,False),beat(20,False,True,False),
                 beat(30,False,c="S"),beat(40,c="V")],segments=((10,100),))
        self.assertEqual(r["state_counts"],{"passed":1,"excluded_scope":1,"unavailable_class":1,"referred_class":1})
        self.assertEqual(r["gate_coverage"]["denominator"],3)
        self.assertEqual(r["coarse_S_fraction_available"]["value"],.5)
        self.assertEqual(r["coarse_V_fraction_gated"]["value"],1.)

    def test_rr_referred_center_not_skipped(self):
        r=stats([beat(10),beat(20,passed=False),beat(30)])
        self.assertEqual(r["rr_observed"]["pair_count"],2)
        self.assertEqual(r["rr_gated_adjacent"]["pair_count"],0)
        self.assertIsNone(r["rr_gated_adjacent"]["mean_rate_bpm"])

    def test_rr_mask_break_and_long_gap(self):
        r=stats([beat(10),beat(30),beat(70)],segments=((0,20),(25,100)))
        self.assertEqual(r["rr_observed"]["pair_count"],0)
        self.assertEqual(r["rr_exclusion_counts"],{"scope_break":1,"outside_configured_rr_range":1})

    def test_rate_and_trend_boundary(self):
        r=stats([beat(40),beat(50),beat(65)])
        self.assertEqual(r["rr_observed"]["mean_rate_bpm"],48.)
        self.assertEqual(sum(v["all_observed"]["pair_count"] for v in r["trend"]),1)

    def test_pattern_members_count_once(self):
        a,b,c=beat(10,c="V"),beat(20,c="V"),beat(30,c="V")
        r=stats([a,b,c],[event(["b10","b20"],10,21),event(["b20","b30"],20,31)])
        self.assertEqual((r["pattern_candidates"],r["pattern_unique_member_beats"]),(2,3))

    def test_bad_members_fail(self):
        with self.assertRaises(ValueError):stats([beat(10)],[event(["missing"],10,11)])
        with self.assertRaises(ValueError):stats([beat(10)],[event(["b10"],10,12)])

    def test_duplicate_beats_fail(self):
        with self.assertRaises(ValueError):stats([beat(10),beat(10)])

    def test_rhythm_availability_and_denominators(self):
        tiles=[tile(0,"candidate",.8),tile(1,"unavailable",None),tile(2,"no_candidate",.2)]
        events=[dict(event_id="r",tile_ids=["t0"],start_sample=0,end_sample=10,
                     review_reasons=["censored"],onset_censored=True,offset_censored=True)]
        s=rhythm_statistics(tiles,events,0,30,10)
        self.assertEqual(s["candidate_fraction_available"]["value"],.5)
        self.assertEqual(s["candidate_fraction_observed"]["value"],1/3)
        self.assertEqual(s["unavailable_seconds"],1.)

    def test_missing_all_unavailable(self):
        s=rhythm_statistics([tile(0,"unavailable",None)],[],0,10,10)
        self.assertIsNone(s["candidate_fraction_available"]["value"])
        self.assertEqual(s["candidate_fraction_observed"]["value"],0)

    def test_cannot_double_count_tiles_or_omit_candidate(self):
        tiles=[tile(0,"candidate",.8)]
        e=dict(event_id="r",tile_ids=["t0"],start_sample=0,end_sample=10,
               review_reasons=[],onset_censored=True,offset_censored=True)
        with self.assertRaises(ValueError):rhythm_statistics(tiles,[],0,10,10)
        with self.assertRaises(ValueError):rhythm_statistics(tiles,[e,{**e,"event_id":"r2"}],0,10,10)

    def test_probability_unavailable_consistency(self):
        with self.assertRaises(ValueError):rhythm_statistics([tile(0,"no_candidate",None)],[],0,10,10)

    def test_projection_removes_reference_and_correctness(self):
        keys=("beat_id","source_sample","predicted_class","in_scope","available","raw_probability",
            "raw_confidence","confidence","alternate_sample","alternate_class","agreement","policies","requires_review","auto_confirm_allowed")
        r={k:None for k in keys};r.update(reference_class="V",reference_sample=100,correct=True)
        self.assertEqual(set(beat_projection(r)),set(keys))

    def test_json_schema_rejects_clinical_claim_and_extra_reference(self):
        try: from jsonschema import Draft202012Validator
        except ImportError: self.skipTest("optional jsonschema dependency")
        schema=json.loads((Path(__file__).resolve().parents[1]/"schemas/research_bundle_v0.1.json").read_text())
        Draft202012Validator.check_schema(schema)
        root=dict(schema_version="0.1.0",purpose="research_only_review_candidates",git_commit="test",
                  upstream_runs={k:{"run_id":"r","metrics_sha256":"0"*64} for k in ("h2","h4","h6","h7","h8","h9")},
                  requires_review=True,auto_confirm_allowed=False,records=[])
        v=Draft202012Validator(schema);self.assertTrue(v.is_valid(root))
        root["auto_confirm_allowed"]=True;self.assertFalse(v.is_valid(root))
        root["auto_confirm_allowed"]=False;root["reference_class"]="N";self.assertFalse(v.is_valid(root))


if __name__=="__main__":unittest.main()
