import unittest
from ecg_core.evaluation.qrs_guard import guard, native_sample, dense_scores, pool_scores
from ecg_core.training.h3_long_qrs import dense_reference, aligned_candidates
from scripts.workbench import make_plan
import json
from scripts.workbench import sha256

def wave(p, name="QRS", score=.9):
    return dict(wave=name,peak_sample=p,onset_sample=p-1,offset_sample=p+1,end_sample_exclusive=p+2,
                peak_score=score,segment_score=score)

class TestLongQRS(unittest.TestCase):
    def test_duplicates_and_pt_preserved(self):
        raw=[wave(90),wave(100),wave(110),wave(140,"T"),wave(250)]
        selected,d=guard(raw,[100],500,40)
        self.assertEqual([w["peak_sample"] for w in selected],[100,140])
        self.assertEqual((d["raw_qrs"],d["primary_qrs"],d["review_only_qrs"]),(4,1,3))
        self.assertEqual(len(d["dispositions"]),4)
        self.assertTrue(all(x["requires_review"] for x in d["dispositions"]))
        self.assertEqual(raw[0]["peak_sample"],90)
    def test_rescue_and_no_fabrication(self):
        raw=[wave(100),wave(200),wave(210),wave(350,score=.4)]
        selected,d=guard(raw,[100,500],500,40,.6)
        self.assertEqual([w["peak_sample"] for w in selected],[100,200])
        self.assertEqual(d["unmatched_observed_anchors"],[500])
        self.assertEqual(d["review_only_qrs"],2)
        self.assertEqual(guard(raw,[],500,40)[0],[])
    def test_one_to_one_and_ties(self):
        raw=[wave(100),wave(110),wave(120)]
        selected,d=guard(raw,[100,120],500,80)
        self.assertEqual([w["peak_sample"] for w in selected],[100,120])
        self.assertEqual(d["reasons"]["competing_anchor_candidate"],1)
    def test_exact_native_mapping(self):
        self.assertEqual(native_sample(500,257,1000),257)
        self.assertEqual(native_sample(257,500,1000,257),500)
        self.assertEqual(native_sample(999,257,20),19)
    def test_dense_annotation_fail_closed(self):
        self.assertEqual(dense_reference([1,2,3],["N","+","V"],10)[0],[1,3])
        for s in ("~","?","p"):
            with self.assertRaises(ValueError):dense_reference([1,2],["N",s],10)
    def test_dense_duplicates_count_and_pooling(self):
        a=dense_scores([100,200],{"model":[100,100]},500,[50])["model"]["50"]
        self.assertEqual((a["tp"],a["fp"],a["fn"]),(1,1,1))
        pooled=pool_scores([a,a]);self.assertEqual((pooled["tp"],pooled["fp"],pooled["fn"]),(2,2,2))
    def test_record_alignment(self):
        rows={"waves":[{"record_id":"x","candidates":[]}]}
        self.assertEqual(aligned_candidates(rows,[{"record_id":"x"}]),[[]])
        with self.assertRaises(ValueError):aligned_candidates(rows,[{"record_id":"y"}])

class TestIntegrityDependency(unittest.TestCase):
    def test_explicit_monitor_gate_only_unique_verified(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);exp=p/"experiments";exp.mkdir()
            monitor=dict(id="A",state="monitor",prefix="a_",required_artifacts=["artifact.json"],note="integrity")
            nxt=dict(id="B",state="ready",prefix="b_",verified_requires=["A"],device="cpu",
                     required_artifacts=["artifact.json"],commands=[["-m","ecg_core.fake"]],note="next")
            registry=dict(schema_version=1,history=[],stages=[monitor,nxt])
            self.assertIsNone(make_plan(p,registry,"x")["next_stage"])
            d=exp/"a_1";d.mkdir();f=d/"artifact.json";f.write_text("{}")
            m=dict(status="complete",identity=dict(git_commit="x"),artifact_sha256={f.name:sha256(f)})
            mp=d/"metrics.json";mp.write_text(json.dumps(m))
            (d/"run_manifest.json").write_text(json.dumps(dict(status="complete",identity=m["identity"],metrics_sha256=sha256(mp))))
            self.assertEqual(make_plan(p,registry,"x")["next_stage"],"B")
            (exp/"a_2").mkdir()
            self.assertIsNone(make_plan(p,registry,"x")["next_stage"])

class TestDenseLoop(unittest.TestCase):
    def test_full_record_loop_mock_reader_and_model(self):
        from pathlib import Path
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        from ecg_core.training.h3_long_qrs import run_incart, read
        cfg=read(Path("configs/m4_h3_long_qrs.json"))
        x=np.zeros((257*1800,1),np.float32)
        class Fake:
            def rdheader(self,*a,**k):
                return SimpleNamespace(sig_name=["I","II"],fs=257,sig_len=len(x))
            def rdrecord(self,*a,**k):
                if k["channels"]!=[1]:raise AssertionError("wrong lead")
                return SimpleNamespace(sig_name=["II"],fs=257,p_signal=x,units=["mV"])
            def rdann(self,*a,**k):
                return SimpleNamespace(sample=[100,200],symbol=["N","V"])
        selection=dict(champion=dict(model="cycle_anchor",threshold=.65,mode="raw"),
                       frozen_baseline=dict(model="v1",threshold=.5,mode="raw"))
        with TemporaryDirectory() as tmp, (
                patch("ecg_core.training.h3_long_qrs.detect_xqrs",return_value=np.array([100,200]))
        ), patch("ecg_core.training.h3_long_qrs.resample_poly",return_value=np.zeros(500*1800,dtype=np.float32)), (
                patch("ecg_core.training.h3_long_qrs.continuous_probs",return_value=None)
        ), patch("ecg_core.training.h3_long_qrs.decode_record",return_value=([wave(195),wave(201),wave(389)],{})):
            summary,files=run_incart(Path(tmp),cfg,{},dict(tolerance_ms=40,rescue_score=None),selection,
                                    lambda name:(2 if name=="cycle_anchor" else 1,None),Fake())
            self.assertEqual(len(files),19)
            self.assertEqual(summary["champion"]["50"]["fp"],19)
            self.assertEqual(summary["guarded"]["50"]["fp"],0)
            self.assertEqual(summary["guarded"]["50"]["tp"],38)
            self.assertTrue(read(Path(tmp)/"incart_evaluation.json")["complete"])
