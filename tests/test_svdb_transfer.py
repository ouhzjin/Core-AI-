import unittest
from pathlib import Path
import numpy as np

from ecg_core.training.svdb_transfer import (
    RECORDS, FS, validate, split_inventory, reference, features, audit_overlap, audit_support,
    rr_signatures, draw_epoch, score_detected, detected_rows, pool_detected)
from ecg_core.training.h3_batch import read

ROOT=Path(__file__).resolve().parents[1]
CFG=read(ROOT/"configs/m7_svdb_transfer.json")
H4=read(ROOT/"configs/m2_beat.json")


class SVDBTransferTests(unittest.TestCase):
    def test_fixed_inventory_reservation(self):
        validate(CFG);s=split_inventory(CFG)
        self.assertEqual([len(x) for x in s.values()],[36,12,30])
        self.assertEqual(set(sum(s.values(),[])),set(RECORDS))
        self.assertEqual(len(RECORDS),78)
        self.assertEqual(s["reserved"][0],"802")
        with self.assertRaises(ValueError):validate(dict(CFG,seed=1))

    def test_native_mask_and_canonical_symbols(self):
        pos,y,valid,counts=reference([0,100,200,300,400,500,590,700,950,1024],
            ["+","N","A","V","[","!","V","]","?","N"],[""]*10,1024)
        self.assertEqual(pos.tolist(),[100,200,300,590]);self.assertEqual(y.tolist(),[0,1,2,2])
        self.assertFalse(valid[0]);self.assertFalse(valid[590]);self.assertFalse(valid[950])
        self.assertTrue(valid[300]);self.assertEqual(counts["out_of_range"],1)

    def test_duplicate_ref_fails(self):
        with self.assertRaises(ValueError):reference([200,200],["N","A"],["",""],1000)

    def test_detected_features_cannot_use_reference_mask(self):
        p=np.array([100,228,356,484,612,740,868])
        a=dict(raw=np.sin(np.arange(1024)*.03).astype(np.float32),ref=p,y=np.arange(7)%3,valid=np.ones(1024,bool))
        a["valid"][350:360]=False
        oracle,ids=features(a,p,"800",H4,True)
        self.assertNotIn(2,ids)
        detect,ids=features(a,p,"800",H4,False)
        self.assertEqual(len(ids),len(p));self.assertNotIn("y",detect)
        a["valid"][:]=False
        again,_=features(a,p,"800",H4,False)
        for k in detect:np.testing.assert_array_equal(detect[k],again[k])

    def test_overlap_and_support(self):
        rng=np.random.default_rng(12);p=np.r_[100,100+np.cumsum(rng.integers(64,193,100))]
        self.assertTrue(rr_signatures(p,128))
        a=dict(ref=p);meta=dict(split="train",signal_sha256="a")
        result=audit_overlap({"800":(a,meta),"801":(a,dict(meta,split="validation"))},{})
        self.assertTrue(result["matches"]);self.assertFalse(result["patient_identity_verified"])
        d=dict(y=np.tile([0,1,2],100),record_id=np.repeat(["800","801"],150))
        self.assertTrue(audit_support(d,CFG)["adequate"])
        self.assertFalse(audit_support(dict(d,record_id=np.repeat("800",300)),CFG)["adequate"])

    def test_replay_and_train_only_hard_indices(self):
        n=dict(y=np.tile([0,1,2],40));o=dict(y=np.tile([0,1,2],60))
        w=np.ones(6);cfg=dict(CFG,draws_per_epoch=96);rng=np.random.default_rng(4)
        order,nh,nn,no=draw_epoch(n,o,w,w,"mixed_hard",rng,cfg,np.array([0,3,6]))
        self.assertEqual((nh,nn,no),(12,48,48));self.assertEqual(sum(order>=len(n["y"])),48)
        order,nh,nn,no=draw_epoch(n,o,w,w,"svdb_only",rng,cfg,np.array([0,3,6]))
        self.assertEqual((nh,nn,no),(0,96,0));self.assertTrue(np.all(order<len(n["y"])))

    def test_unassessed_and_referred_are_not_negative(self):
        p=np.array([100,200,300,400,500,600])
        a=dict(ref=p,y=np.array([0,1,1,0,2,0]),valid=np.ones(800,bool))
        a["valid"][290:310]=False
        probs=np.zeros((len(p),6));probs[np.arange(len(p)),a["y"]]=1
        active=np.array([True,True,True,False,False,False])
        r=score_detected(a,detected_rows(p,np.arange(len(p)),probs),active)
        self.assertEqual(r["unknown_scope_centers"],1)
        self.assertEqual(r["score"]["location"]["tp"],5)
        policy=dict(temperature=1.,gates={"S":None,"V":0.})
        g=score_detected(a,detected_rows(p,np.arange(len(p)),probs,policy),active)
        self.assertEqual(g["score"]["matched_unclassified"],1)
        self.assertEqual(g["score"]["class_scores"]["per_class"]["S"]["fn"],1)
        self.assertEqual(pool_detected([g],active)["classes"]["per_class"]["S"]["recall"],0.)

if __name__=="__main__":unittest.main()
