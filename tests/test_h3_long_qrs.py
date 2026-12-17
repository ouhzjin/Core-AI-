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

class TestReferenceRepair(unittest.TestCase):
    def test_half_open_and_out_of_order(self):
        from ecg_core.training.h3_long_qrs import audit_dense_reference
        ref,counts,audit=audit_dense_reference([10,3,2,-1,11,9],["N","V","N","N","+","N"],10)
        self.assertEqual(ref,[2,3,9])
        self.assertEqual(audit["status"],"scored")
        self.assertTrue(audit["input_out_of_order"])
        self.assertEqual(audit["out_of_range_count"],3)
        self.assertEqual([a["sample"] for a in audit["out_of_range_annotations"]],[10,-1,11])
        self.assertEqual(audit["out_of_range_beats"],2)
        self.assertEqual(sum(counts.values()),6)
    def test_ambiguous_reference_unscorable_not_negative(self):
        from ecg_core.training.h3_long_qrs import audit_dense_reference,incart_summary
        for symbols in (["N","~"],["N","V"]):
            ref,counts,audit=audit_dense_reference([3,3],symbols,10)
            self.assertEqual(audit["status"],"unscorable")
        result=incart_summary([dict(scores=None)],[50])
        self.assertIsNone(result["guarded"]["50"]["f1"])
        self.assertEqual(result["guarded"]["50"]["fp"],0)
        with self.assertRaises(ValueError):audit_dense_reference([1],["N","V"],10)

    def test_failed_dependency_only_unique_failed(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as t:
            p=Path(t);exp=p/"experiments";exp.mkdir()
            monitor=dict(id="OLD",state="monitor",prefix="old_",required_artifacts=["artifact.json"],note="old")
            nxt=dict(id="NEW",state="ready",prefix="next_",failed_requires=["OLD"],device="cpu",
                     required_artifacts=["artifact.json"],commands=[["-m","ecg_core.fake"]],note="recover")
            registry=dict(schema_version=1,history=[],stages=[monitor,nxt])
            self.assertIsNone(make_plan(p,registry,"x")["next_stage"])
            d=exp/"old_1";d.mkdir();(d/"run_manifest.json").write_text(json.dumps(dict(status="failed")))
            self.assertEqual(make_plan(p,registry,"x")["next_stage"],"NEW")
            (exp/"old_2").mkdir()
            self.assertIsNone(make_plan(p,registry,"x")["next_stage"])

    def test_legacy_prefix_reuse_and_remaining_only(self):
        from ecg_core.training.h3_long_qrs import run_incart,read,incart_summary,INCART_METHODS
        from ecg_core.data.butqdb import write_json,hash_file
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from types import SimpleNamespace
        import numpy as np
        cfg=read(Path("configs/m4_h3_long_qrs.json"));ext=cfg["external"]
        raw=np.zeros((257*1800,1),np.float32)
        class Fake:
            def __init__(self):self.calls=[]
            def rdheader(self,rid,**kw):
                self.calls.append(rid)
                return SimpleNamespace(sig_name=["II"],fs=257,sig_len=len(raw))
            def rdrecord(self,*a,**kw):
                return SimpleNamespace(sig_name=["II"],fs=257,p_signal=raw,units=["mV"])
            def rdann(self,rid,*args,**kw):
                if rid==ext["records"][4]:
                    return SimpleNamespace(sample=[200,100,len(raw)],symbol=["V","N","N"])
                if rid==ext["records"][5]:
                    return SimpleNamespace(sample=[100,200],symbol=["N","~"])
                return SimpleNamespace(sample=[100,200],symbol=["N","V"])
        sel=dict(champion=dict(model="cycle_anchor",threshold=.65,mode="raw"),
                 frozen_baseline=dict(model="v1",threshold=.5,mode="raw"))
        policy=dict(tolerance_ms=40,rescue_score=None)
        with TemporaryDirectory() as tmp, (
                patch("ecg_core.training.h3_long_qrs.detect_xqrs",return_value=np.array([100,200]))
        ), patch("ecg_core.training.h3_long_qrs.resample_poly",return_value=np.zeros(500*1800,dtype=np.float32)), (
                patch("ecg_core.training.h3_long_qrs.continuous_probs",return_value=None)
        ), patch("ecg_core.training.h3_long_qrs.decode_record",return_value=([wave(195),wave(201),wave(389)],{})):
            root=Path(tmp);source=root/"old";source.mkdir()
            run_incart(source,cfg,{},policy,sel,lambda name:(2,None),Fake())
            index=read(source/"incart_index.json");r=read(source/"incart_evaluation.json")
            # Simulate old release partial index and rows (no reference-audit fields).
            index["records"]=index["records"][:4];r["records"]=r["records"][:4];r["complete"]=False
            for entry,row in zip(index["records"],r["records"],strict=True):
                filename=entry["artifact"];old=read(source/filename);old.pop("reference_audit")
                write_json(source/filename,old);entry["sha256"]=hash_file(source/filename)
                row.pop("reference_audit")
            r["summary"]=incart_summary(r["records"],cfg["dense_tolerance_ms"])
            write_json(source/"incart_index.json",index);write_json(source/"incart_evaluation.json",r)
            out=root/"continue";out.mkdir();fake=Fake()
            summary,files=run_incart(out,cfg,{},policy,sel,lambda name:(2,None),fake,resume_dir=source)
            self.assertEqual(fake.calls,ext["records"][4:])
            self.assertEqual(len(files),19)
            report=read(out/"incart_evaluation.json")
            self.assertTrue(report["complete"])
            self.assertEqual(report["scored_records"],18)
            self.assertEqual(report["unscored_records"],[ext["records"][5]])
            self.assertEqual(report["out_of_range_annotations"],1)
            self.assertEqual(summary["guarded"]["50"]["tp"],36)
            for v in index["records"]:
                self.assertEqual(hash_file(out/v["artifact"]),v["sha256"])
            # Corrupt archive must not be reused.
            (source/index["records"][0]["artifact"]).write_text("{}")
            bad=root/"bad";bad.mkdir()
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                run_incart(bad,cfg,{},policy,sel,lambda name:(2,None),Fake(),resume_dir=source)
