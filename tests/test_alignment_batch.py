import unittest
from pathlib import Path
import numpy as np

from ecg_core.training.alignment_batch import (
    validate,work_target,score_map,cascade_counts,localization,pool_location,loc_objective,full_gate)
from ecg_core.training.svdb_transfer import score_detected,detected_rows,pool_detected
from ecg_core.training.h3_batch import read

ROOT=Path(__file__).resolve().parents[1]
CFG=read(ROOT/"configs/m8a_alignment.json")


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.a=dict(raw=np.sin(np.arange(1024)/20).astype(np.float32),
                    ref=np.array([100,200,300,400,500,600,700]),
                    y=np.array([0,1,2,0,2,1,0]),valid=np.ones(1024,bool))
        self.a["valid"][290:310]=False
        self.active=np.ones(6,bool)

    def test_config_and_work_target(self):
        validate(CFG)
        with self.assertRaises(ValueError):validate(dict(CFG,selection_scope="test"))
        w=work_target(self.a)
        self.assertEqual(len(w["work"]),2000)
        self.assertTrue(w["target"][195])
        self.assertFalse(w["valid"][586])
        self.assertFalse(w["target"][586])
        self.assertTrue(np.all(w["target"][~w["valid"]]==0))

    def test_matched_and_unknown_not_negative_class(self):
        p=np.array([100,205,301,403,510,601,719,900])
        ix=np.arange(len(p))
        t,s=score_map(self.a,p,ix)
        np.testing.assert_array_equal(t,[0,1,-2,0,-1,1,-1,-1])
        np.testing.assert_array_equal(s,[3,2,1,0,0,0])
        q=np.eye(6)[[0,1,2,0,2,1,0,0]]
        result=cascade_counts(q,t,s,self.active)
        # Missed class V reference still counts as FN, unmatched predictions as FP.
        self.assertEqual(result["per_class"]["V"]["fn"],1)
        self.assertEqual(result["per_class"]["V"]["fp"],1)
        slow=pool_detected([score_detected(self.a,detected_rows(p,ix,q),self.active)],self.active)
        self.assertEqual(result,slow["classes"])
        gate=full_gate(q,t,s,self.active,CFG)
        self.assertIsNone(gate["gates"]["V"])

    def test_partial_crop_does_not_remove_ref_support(self):
        p=np.array([100,200,400,500,600,700])
        t,s=score_map(self.a,p,np.array([0,1,2,4,5]))
        q=np.eye(6)[[0,1,0,1,0]]
        self.assertEqual(cascade_counts(q,t,s,self.active)["per_class"]["V"]["fn"],1)

    def test_class_timing_metrics(self):
        p=np.array([100,200,400,514,600,700])
        a=pool_location([localization(self.a,p)])
        self.assertEqual(a["50"]["by_class"]["V"]["matched"],0)
        self.assertEqual(a["150"]["by_class"]["V"]["matched"],1)
        self.assertAlmostEqual(a["150"]["by_class"]["V"]["timing_mae_ms"],14*1000/128)
        self.assertLess(loc_objective(a),1.)

if __name__=="__main__":unittest.main()
