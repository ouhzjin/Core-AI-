import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from ecg_core.evaluation.delineation_v2 import cycle_targets, input_channels, decode_structured, choose_trial, rank_report
from ecg_core.data.ludb_training import make_targets
from ecg_core.evaluation.qtdb_external import (parse_manual, native_candidates, sparse_eval, sparse_summary,
                                              continuous_probs, window_starts, run_external)
from ecg_core.training.h3_batch import perturb


def w(name,a,p,b,score=.8):
    return dict(wave=name,onset_sample=a,peak_sample=p,offset_sample=b,end_sample_exclusive=b+1,
                segment_score=score,peak_score=score,requires_review=True,auto_confirm_allowed=False)


class TestBatch(unittest.TestCase):
    def test_complete_cycle_mask_and_missing_p(self):
        record=dict(annotation_status="complete_triplets",waves=[w("P",10,12,15),w("QRS",20,22,25),w("T",35,40,45)])
        y,old=make_targets(record,60,1)
        y2,mask=cycle_targets(record,60,1)
        np.testing.assert_array_equal(y,y2)
        self.assertTrue((mask[:,10:46]==1).all())
        self.assertTrue((mask[:,46:]==0).all())
        self.assertTrue(np.all(mask>=old))
        missing=dict(annotation_status="complete_triplets",waves=record["waves"][1:])
        self.assertEqual(cycle_targets(missing,60,1)[1][0].sum(),0)

    def test_anchor_input_is_local_and_valid(self):
        x=input_channels(np.zeros(60),[10,50],4)
        self.assertEqual(x.shape,(2,60));self.assertEqual(x[1,10],1);self.assertEqual(x[1,15],0)
        self.assertTrue((input_channels(np.zeros(60),[])[1]==0).all())
        with self.assertRaises(ValueError):input_channels(np.zeros(60),[10,10])

    def test_structured_gap_and_ranking(self):
        candidates=[w("QRS",10,12,15),w("T",25,30,35),w("P",40,42,45,.5),
                    w("P",50,52,55,.9),w("QRS",70,72,75),w("QRS",120,122,125)]
        decoded,counts=decode_structured(candidates,[12,72,122],500,10)
        self.assertEqual(counts["selected_p"],1)
        self.assertIn(52,[x["peak_sample"] for x in decoded])
        self.assertNotIn(42,[x["peak_sample"] for x in decoded])
        # An unmatched observed anchor forbids an association across that gap.
        d,c=decode_structured(candidates,[12,47,72,122],500,10)
        self.assertEqual(c["selected_p"],0)
        self.assertEqual(c["selected_t"],0)

    def test_order_conflict_rejected(self):
        c=[w("QRS",5,7,9),w("P",20,25,30),w("T",40,45,50),w("QRS",70,73,75)]
        d,stats=decode_structured(c,[7,73],500,10)
        self.assertEqual([x["wave"] for x in d],["QRS","QRS"])
        self.assertEqual(stats["order_conflicts"],1)

    def test_validation_choice(self):
        report=dict(waves=dict(macro_f1=.8),intervals={"PR":{"reference_correct_coverage":.4},"QT":{"reference_correct_coverage":.6}})
        self.assertAlmostEqual(rank_report(report),.65)
        trials=[dict(objective=.5,wave_macro_f1=.9,threshold=.35,order=0),
                dict(objective=.6,wave_macro_f1=.7,threshold=.65,order=1)]
        self.assertEqual(choose_trial(trials)["order"],1)

    def test_qtdb_partial_and_unknown(self):
        a=parse_manual([1,2,3,4,5,6,7,8,9,10],["(","p",")","(","N",")","t",")","u",")"],20)
        self.assertIsNone(a["waves"][2]["onset_sample"])
        self.assertEqual(a["waves"][2]["offset_sample"],8)
        self.assertEqual(a["unparsed_indices"],[8,9])
        p=[w("P",1,2,3),w("P",11,12,13),w("QRS",4,5,6),w("T",7,7,8)]
        s=sparse_summary(sparse_eval(a["waves"],p,250,4))
        self.assertEqual(s["P"]["unmatched_candidates_unknown"],1)
        self.assertEqual(s["T"]["conditional_error_ms"]["onset"]["n"],0)
        self.assertEqual(s["T"]["conditional_error_ms"]["offset"]["n"],1)
        self.assertNotIn("precision",s["P"])

    def test_continuous_window_and_mapping(self):
        cfg=dict(source_samples=20,batch_size=2,anchor_radius_samples=2,external=dict(hop_samples_at_500hz=15))
        x=np.zeros(53,dtype=np.float32);a=np.array([10,25,45])
        p=continuous_probs(x,a,2,lambda xx:np.full((len(xx),6,20),.75,dtype=np.float32),cfg)
        self.assertEqual(p.shape,(6,53));self.assertTrue((p==.75).all())
        self.assertEqual(window_starts(53,20,15),[0,15,30,33])
        n=native_candidates([w("QRS",10,13,18)],30)[0]
        self.assertEqual((n["onset_sample"],n["peak_sample"],n["offset_sample"]),(5,7,9))
        self.assertEqual(n["work_samples_500hz"]["peak_sample"],13)

    def test_perturbation_reproducible(self):
        x=np.zeros(5000,dtype=np.float32)
        for condition in ("white_0p03mv","wander_0p15mv","mixed_burst"):
            np.testing.assert_array_equal(perturb(x,condition,42),perturb(x,condition,42))
            self.assertGreater(float(np.std(perturb(x,condition,42))),0)
        self.assertEqual(float(x.sum()),0)

    def test_external_full_fake_reader(self):
        # Whole-loop source metadata/record accounting with mock WFDB; no claim of actual source or neural inference.
        class Fake:
            def rdrecord(self,*a,**kw):
                return SimpleNamespace(fs=250,p_signal=np.zeros((50,1)),units=["mV"],sig_name=["mock"])
            def rdann(self,*a,**kw):
                return SimpleNamespace(sample=[3,4,5,8,9,10,14,16],symbol=["(","p",")","(","N",")","t",")"])
        cfg=dict(source_fs_hz=500,source_samples=20,batch_size=4,anchor_radius_samples=2,min_candidate_samples=2,
                 anchor_tolerance_ms=80,external=dict(dataset="qtdb",version="1.0.0",pn_dir="qtdb/1.0.0",annotation="q1c",
                 lead_index=0,source_fs_hz=250,hop_samples_at_500hz=16,peak_tolerance_ms=50,
                 records_by_source={"mock":[str(i) for i in range(29)]}))
        methods={"baseline":dict(channels=1,threshold=.5,mode="raw")}
        with tempfile.TemporaryDirectory() as d,patch("ecg_core.evaluation.qtdb_external.detect_xqrs",return_value=np.array([9])):
            r=run_external(Path(d),cfg,methods,Fake(),
                           lambda _:lambda xx:np.zeros((len(xx),6,20),dtype=np.float32))
            self.assertEqual(r["records"],29)
            self.assertEqual(len(r["record_artifacts"]),29)
            self.assertTrue(all((Path(d)/f).is_file() for f in r["record_artifacts"]))
            self.assertEqual(r["summary"]["baseline"]["P"]["annotated_peaks"],29)
            self.assertEqual(r["summary"]["baseline"]["P"]["matched_peaks"],0)
            self.assertTrue((Path(d)/"external_evaluation.json").is_file())


if __name__=="__main__":unittest.main()
