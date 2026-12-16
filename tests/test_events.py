import json
from pathlib import Path
import unittest

import numpy as np
from ecg_core.evaluation.events import (excerpt_ranges,window_starts,fuse_tiles,decode_states,
    candidate_events,clipped_reference,match_events,score_excerpt,aggregate,select_rule,METHODS)
from ecg_core.evaluation.event_pilot import infer_excerpt,validate_config
from ecg_core.evaluation.h6_audit import scale_rr,logistic_probabilities

CONFIG=json.loads((Path(__file__).parents[1]/"configs/m3_events.json").read_text())
FIXED=CONFIG["rules"][0]
HYST=CONFIG["rules"][1]


def tiles(n,hop=10):
    return [{"start_sample":i*hop,"end_sample":(i+1)*hop} for i in range(n)]


class TestEvents(unittest.TestCase):
    def test_ranges(self):
        validate_config(CONFIG)
        r=excerpt_ranges(9205759)
        self.assertEqual(r[0],(0,900000))
        self.assertEqual(len(r),3)
        self.assertEqual(r[-1][1]//3750*3750,r[-1][1])
        self.assertTrue(all(a[1]<b[0] for a,b in zip(r,r[1:])))
        self.assertLessEqual(r[-1][1],9205759)
        with self.assertRaises(ValueError):excerpt_ranges(1)

    def test_window_fusion(self):
        starts=window_starts(0,40,20,10)
        self.assertEqual(starts,[0,10,20])
        rows=[{"start_sample":s,"afib_probability":dict.fromkeys(METHODS,v)} for s,v in zip(starts,[.2,.8,None])]
        t=fuse_tiles(rows,0,40,20,10)
        self.assertEqual([t[i]["afib_probability"]["waveform"] for i in range(4)],[.2,.5,None,None])
        self.assertEqual(t[1]["covering_window_indices"],[0,1])
        with self.assertRaises(ValueError):fuse_tiles(rows[1:],0,40,20,10)

    def test_hysteresis_break(self):
        p=[.2,.7,.8,.45,.3,None,.7,.55,.7,.8,None,.9]
        result=decode_states(p,HYST)
        self.assertEqual(result,[0,1,1,1,0,None,0,0,1,1,None,0])
        ev=candidate_events(tiles(len(p)),result)
        self.assertEqual([(e["start_sample"],e["end_sample"]) for e in ev],[(10,40),(80,100)])
        self.assertFalse(ev[0]["onset_censored"]);self.assertTrue(ev[1]["offset_censored"])
        self.assertTrue(all(e["requires_review"] for e in ev))

    def test_duration_conservation_unsupported(self):
        # A mixed tile at [10,20) straddles a true boundary at sample 17.
        # [30,40) is unavailable; underlying AFL stays unsupported.
        ref=[(0,17,"(N"),(17,30,"(AFIB"),(30,35,"(AFIB"),(35,48,"(AFL"),(48,60,"(N")]
        r=score_excerpt(tiles(6),[0,1,1,None,1,0],ref)
        c=r["counts"]
        self.assertEqual((c["tp_samples"],c["fp_samples"],c["tn_samples"],c["af_unavailable_samples"]),(13,9,20,5))
        self.assertEqual(c["unsupported_reference_samples"],13)
        self.assertEqual(c["unsupported_candidate_af_samples"],8)
        self.assertEqual(c["unsupported_unavailable_samples"],5)
        self.assertEqual(sum(c[k] for k in ("tp_samples","fp_samples","fn_other_samples","tn_samples","af_unavailable_samples","other_unavailable_samples","unsupported_reference_samples")),60)
        a=aggregate([r],fs=1)
        self.assertAlmostEqual(a["af_sensitivity_including_unavailable"],13/18)
        self.assertEqual(a["af_sensitivity_when_available"],1)
        self.assertEqual(a["counts"]["candidate_events"],2)

    def test_match_boundaries(self):
        ref=[(0,10,"(N"),(10,40,"(AFIB"),(40,60,"(N")]
        d=score_excerpt(tiles(6),[0,0,1,1,1,0],ref,.5)
        self.assertEqual(d["counts"]["event_tp"],1)
        self.assertEqual(d["matches"][0]["onset_error_samples"],10)
        self.assertEqual(d["matches"][0]["offset_error_samples"],10)
        self.assertEqual(d["counts"]["event_fp"],0)
        self.assertEqual(d["counts"]["event_fn"],0)
        a=aggregate([d],fs=10)
        self.assertEqual(a["onset_mae_seconds"],1)
        self.assertEqual(a["offset_mae_seconds"],1)
        d=score_excerpt(tiles(6),[1,1,1,1,1,1],[(0,60,"(AFIB")])
        self.assertEqual(d["counts"]["event_tp"],1)
        self.assertIsNone(d["matches"][0]["onset_error_samples"])
        self.assertEqual(d["counts"]["ref_censored_events"],1)

    def test_no_false_negative_from_unknown_label(self):
        r=score_excerpt(tiles(4),[1,1,None,1],[(0,40,"(AFL")])
        a=aggregate([r],fs=1)
        self.assertEqual(a["counts"]["event_fp"],0)
        self.assertIsNone(a["event_f1"])
        self.assertIsNone(a["known_coverage"])
        self.assertEqual(a["unsupported_candidate_af_seconds"],30)

    def test_iou_one_to_one(self):
        def e(s,t):return {"start_sample":s,"end_sample":t,"onset_censored":False,"offset_censored":False}
        # One prediction cannot claim two reference episodes.
        matches=match_events([e(0,10),e(10,20)],[e(0,20)],.5)
        self.assertEqual(len(matches),1)
        self.assertEqual(matches[0]["iou"],.5)
        self.assertEqual(match_events([e(0,10)],[e(10,20)],.5),[])
        self.assertEqual(clipped_reference([(0,10,"(N"),(10,20,"(AFIB"),(20,30,"(AFIB")],5,25),[(5,10,"(N"),(10,25,"(AFIB")])

    def test_rule_selection(self):
        rules=CONFIG["rules"]
        rows={r["id"]:{"af_time_f1_including_unavailable":.4,"event_f1":.5} for r in rules}
        self.assertEqual(select_rule(rows,rules),FIXED)
        rows[rules[1]["id"]]["event_f1"]=.6
        self.assertEqual(select_rule(rows,rules),rules[1])

    def test_inference_quality_and_rr(self):
        class Fake:
            def predict(self,x,rr):
                return {h:np.ones(len(x))*.8 for h in METHODS}
        fs=250;win=7500;hop=3750
        x=np.sin(np.arange(4*hop)/12).astype("float32")
        windows,t=infer_excerpt(x,0,fs,win,hop,Fake(),lambda x,fs:np.array([1,2]))
        self.assertEqual(len(windows),3)
        self.assertTrue(all(r["rr_status"]=="insufficient_rr" for r in windows))
        self.assertTrue(all(e["afib_probability"]["waveform"]==.8 for e in t))
        self.assertTrue(all(e["afib_probability"]["fusion"] is None for e in t))
        x[0:125]=0
        windows,t=infer_excerpt(x,0,fs,win,hop,Fake(),lambda x,fs:np.arange(0,len(x),250))
        self.assertEqual(windows[0]["signal_status"],"flat_0p5s")
        self.assertIsNone(t[0]["afib_probability"]["waveform"])
        self.assertIsNone(t[1]["afib_probability"]["waveform"])
        self.assertEqual(t[2]["afib_probability"]["rr_logistic"],.8)

    def test_baseline(self):
        baseline={"mean":[0]*9,"scale":[1]*9,"coefficients":[[0]*9],"intercept":[0]}
        r=scale_rr(np.ones((2,9),dtype=np.float32),baseline)
        self.assertEqual(r.dtype,np.float32)
        self.assertTrue(np.array_equal(logistic_probabilities(r,baseline),[.5,.5]))
        baseline["scale"][0]=0
        with self.assertRaises(ValueError):scale_rr(r,baseline)

    def test_mocked_orchestration_and_resume(self):
        """Synthetic IO/inference fixture, no actual AFDB or torch dependency."""
        import sys
        import tempfile
        import types
        from unittest.mock import patch
        from ecg_core.evaluation import event_pilot as pilot
        from ecg_core.data.afdb_rhythm import sha256
        fs=250;length=45000
        source=types.SimpleNamespace(fs=fs,sig_len=length,sig_name=["ECG1"],units=["mV"])
        ann=types.SimpleNamespace(sample=np.array([0,7500,22500,37500]),symbol=["+"]*4,aux_note=["(N","(AFIB","(N","(AFIB"])
        intervals=[[0,7500,"(N"],[7500,22500,"(AFIB"],[22500,37500,"(N"],[37500,45000,"(AFIB"]]
        def record(rid,pn_dir,sampfrom,sampto,channels,physical):
            return types.SimpleNamespace(fs=fs,sig_name=["ECG1"],units=["mV"],p_signal=np.sin(np.arange(sampfrom,sampto)/12)[:,None])
        wfdb=types.SimpleNamespace(__version__="mock",rdheader=lambda *a,**k:source,rdann=lambda *a,**k:ann,rdrecord=record)
        fake_torch=types.SimpleNamespace(__version__="mock",use_deterministic_algorithms=lambda a:None,
            backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False)),version=types.SimpleNamespace(cuda=None))
        h6_config={"sampling_rate_hz":fs,"pn_dir":"mock","split_groups":{"validation":["v"],"test":["t"]}}
        m={"records":{rid:{"length":length,"source_lead":"ECG1","source_unit":"mV","intervals":intervals}
                      for rid in ("v","t")}}
        audit=lambda *a,**k:(None,None,None,{},m,{}, {},[],{"h6_git_commit":CONFIG["h6_git_commit"]})
        class Fake:
            def __init__(self,*a):pass
            def predict(self,x,rr):
                return {h:np.linspace(.2,.8,len(x)) for h in METHODS}
        orig=pilot.infer_excerpt
        def infer(*a,**k):return orig(*a,**k,detector=lambda x,fs:np.arange(0,len(x),250))
        # Fail once on test source read; resume must reuse validation file hashes and selection.
        call={"failed":False}
        def may_fail(rid,**kw):
            if rid=="t" and not call["failed"]:
                call["failed"]=True
                raise TimeoutError("mock interruption")
            return record(rid,**kw)
        wfdb.rdrecord=may_fail
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run"
            with patch.dict(sys.modules,{"torch":fake_torch}),patch.object(pilot,"audit_h6",side_effect=audit),patch.object(pilot,"FrozenRhythm",Fake),patch.object(pilot,"reproduce",return_value={}),patch.object(pilot,"excerpt_ranges",return_value=[(0,15000),(15000,30000),(30000,45000)]),patch.object(pilot,"infer_excerpt",side_effect=infer),patch.object(pilot.subprocess,"check_output",return_value="mock-revision"):
                with self.assertRaisesRegex(TimeoutError,"mock interruption"):
                    pilot.run_pilot(CONFIG,h6_config,tmp,tmp,run,"cpu",wfdb_module=wfdb)
                partial=json.loads((run/"run_manifest.json").read_text())
                self.assertEqual(partial["status"],"failed")
                self.assertEqual(len(partial["inference_sha256"]),3)
                selected=sha256(run/"selection.json")
                result=pilot.run_pilot(CONFIG,h6_config,tmp,tmp,run,"cpu",resume=True,wfdb_module=wfdb)
            self.assertEqual(result["status"],"complete")
            self.assertEqual(sha256(run/"selection.json"),selected)
            self.assertEqual(set(result["reports"]),{"validation","test"})
            self.assertEqual(result["reports"]["test"]["waveform"]["selected"]["aggregate"]["all_excerpt_seconds"],180)
            self.assertEqual(set(result["reports"]["validation"]),set(METHODS))
            self.assertEqual(len(result["artifact_sha256"]),19)
            for name,hash_ in result["artifact_sha256"].items():self.assertEqual(sha256(run/name),hash_)
