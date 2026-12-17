import json
from pathlib import Path
import unittest
import numpy as np
from ecg_core.evaluation.patterns import (validate_config,make_stream,detect_patterns,match_pattern_events,score_events,summarize,inventory)
from ecg_core.evaluation.pattern_pilot import evaluate_record,group_report

CFG=json.loads((Path(__file__).parents[1]/"configs/m3_patterns.json").read_text())


def stream(seq,positions=None,mask=None,scores=None,threshold=0.):
    positions=np.asarray(positions if positions is not None else np.arange(len(seq))*360+100,dtype=np.int64)
    if mask is None:mask=np.ones(int(positions[-1])+500,dtype=bool)
    scores=[None]*len(seq) if scores is None else scores
    rows=make_stream(positions,mask,{int(p):(c,s) for p,c,s in zip(positions,seq,scores)},threshold)
    return rows,mask


class TestPatterns(unittest.TestCase):
    def test_config(self):
        validate_config(CFG)
        with self.assertRaises(ValueError):
            validate_config({**CFG,"min_periodic_anchors":2})

    def test_periodic_maximal(self):
        rows,mask=stream("NVNVNVNVNNVNNVNNV")
        ev=detect_patterns(rows,mask,CFG)
        self.assertEqual([e["kind"] for e in ev],["V_BIGEMINY","V_TRIGEMINY"])
        self.assertEqual([e["ectopic_count"] for e in ev],[4,4])
        self.assertEqual(ev[0]["ectopic_samples"][-1],ev[1]["ectopic_samples"][0])
        self.assertTrue(all(e["requires_review"] for e in ev))
        self.assertTrue(ev[0]["onset_censored"]);self.assertTrue(ev[1]["offset_censored"])

    def test_s_pattern_and_consecutive_no_nested_pairs(self):
        rows,mask=stream("NSNSNSNSSNSSSNSSSSN")
        ev=detect_patterns(rows,mask,CFG)
        self.assertEqual([e["kind"] for e in ev],["S_BIGEMINY","S_PAIR","S_TRIPLET","S_RUN_4PLUS"])
        self.assertEqual([e["ectopic_count"] for e in ev],[4,2,3,4])
        self.assertEqual(ev[-1]["end_sample_exclusive"],ev[-1]["member_samples"][-1]+1)

    def test_unsupported_barrier(self):
        rows,mask=stream("VNVFNVNV")
        self.assertFalse(detect_patterns(rows,mask,CFG))
        self.assertEqual(inventory(rows)["availability"]["unsupported_pattern_class"],1)
        rows,mask=stream(["V","N","V",None,"N","V","N","V"])
        self.assertFalse(detect_patterns(rows,mask,CFG))
        self.assertEqual(inventory(rows)["availability"]["classification_unavailable"],1)

    def test_source_gap_and_observed_gap(self):
        rows,mask=stream("VNVNV")
        mask[1020:1022]=False
        self.assertFalse(detect_patterns(rows,mask,CFG))
        rows,mask=stream("VNVNV",positions=[100,460,820,2300,2660])
        self.assertFalse(detect_patterns(rows,mask,CFG))

    def test_gate_does_not_delete_observation(self):
        rows,mask=stream("VNVNV",scores=[.95,.95,.6,.95,.95],threshold=.7)
        self.assertEqual(len(rows),5)
        self.assertEqual(rows[2]["availability"],"low_score")
        self.assertFalse(detect_patterns(rows,mask,CFG))
        # A low score between two ectopic observations must not create a pair.
        rows,mask=stream("VNV",scores=[.95,.2,.95],threshold=.7)
        self.assertFalse(detect_patterns(rows,mask,CFG))

    def test_censored_pairs(self):
        rows,mask=stream("VV")
        ev=detect_patterns(rows,mask,CFG)
        self.assertEqual(ev[0]["kind"],"V_PAIR")
        self.assertTrue(ev[0]["onset_censored"]);self.assertTrue(ev[0]["offset_censored"])
        rows,mask=stream("NVVN")
        ev=detect_patterns(rows,mask,CFG)
        self.assertFalse(ev[0]["onset_censored"]);self.assertFalse(ev[0]["offset_censored"])

    def test_strict_and_relaxed(self):
        rows,mask=stream("NVNVNVN")
        ref=detect_patterns(rows,mask,CFG)
        rows,mask=stream("NVNVNVNVN")
        pred=detect_patterns(rows,mask,CFG)
        mapping={r["source_sample"]:r["source_sample"] for r in rows[:-2]}
        self.assertEqual(match_pattern_events(ref,pred,mapping,"exact_evidence"),[])
        m=match_pattern_events(ref,pred,mapping,"anchor_overlap")
        self.assertEqual(len(m),1);self.assertAlmostEqual(m[0]["anchor_jaccard"],.75)
        self.assertEqual(summarize([score_events(ref,pred,m)])["micro"]["tp"],1)
        self.assertIsNone(summarize([score_events([],[],[])])["micro"]["f1"])

    def test_wrong_class_not_matched(self):
        r,mask=stream("NVNVNVN");p,_=stream("NSNSNSN")
        ref=detect_patterns(r,mask,CFG);pred=detect_patterns(p,mask,CFG)
        self.assertEqual(match_pattern_events(ref,pred,{x["source_sample"]:x["source_sample"] for x in r},"anchor_overlap"),[])
        c=summarize([score_events(ref,pred,[])])
        self.assertEqual(c["micro"]["fp"],1);self.assertEqual(c["micro"]["fn"],1)

    def test_cascade_missed_beat_not_repaired_by_reference(self):
        # A missed intervening N makes two V appear adjacent in the observed stream.
        rows,mask=stream("NVNVN");ref=detect_patterns(rows,mask,CFG)
        pos=np.array([r["source_sample"] for r in rows])
        a={"ref":pos,"labels":np.array(list("NVNVN")),"valid":mask}
        meta={"record_id":"x","patient_group":"g","split":"test","lead":"MLII"}
        idx=[0,1,3,4];pred=pos[idx]
        classes={int(pos[i]):("NVNVN"[i],.95) for i in idx}
        d=evaluate_record(a,meta,(rows,ref),pred,classes,"xqrs_h4","argmax",0.,CFG)
        self.assertEqual(d["candidate_events"][0]["kind"],"V_PAIR")
        self.assertEqual(d["coverage"]["location_fn"],1)
        self.assertEqual(group_report([d])["exact_evidence"]["overall"]["micro"]["fp"],1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            make_stream(np.array([1,1]),np.ones(10,dtype=bool),{})
        with self.assertRaises(ValueError):
            make_stream(np.array([1]),np.ones(10,dtype=bool),{2:("V",1.)})
