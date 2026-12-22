import copy
import unittest
from pathlib import Path
import numpy as np
from ecg_core.training.sequence_batch import (FS,K,KINDS,D,read,validate,windows,supervision,
    sequence_input,tensors,pattern_evidence,evaluate,choose,retain)
CFG=read(Path(__file__).resolve().parents[1]/"configs/m8b_sequence.json")


class SequenceTest(unittest.TestCase):
    def fixture(self):
        c=np.array([128,256,384,512,640,768,896,1024],np.int64)
        valid=np.ones(1280,bool);valid[896]=False
        p=np.zeros((len(c),K),np.float32);p[np.arange(len(c)),[2,0,2,0,2,0,2,0]]=1
        a=dict(raw=np.zeros(len(valid),np.float32),valid=valid,ref=c[[0,1,2,3,4,5,7]],y=np.array([2,0,2,0,2,0,0]))
        i=np.arange(len(c))
        target,y,known,support=supervision(a,c,i)
        f=sequence_input(dict(rr=np.zeros((len(c),8)),context=np.zeros((len(c),13))),p)
        r=dict(centers=c,ids=i,p=p,x=f,target=target,membership=y,known=known,support=support)
        return a,r

    def test_config(self):
        validate(CFG)
        c=dict(CFG,epochs=0)
        with self.assertRaises(ValueError):validate(c)

    def test_segments_gap_and_missing_crop(self):
        c=np.array([0,128,256,1024,1152,1280])
        self.assertEqual(windows(c,np.array([0,1,3,5])),[(0,2),(2,3),(3,4)])
        self.assertEqual(windows(c,np.array([0,1,2,3,4,5])),[(0,3),(3,6)])

    def test_proxy_membership_and_unknown(self):
        a,r=self.fixture();k=KINDS.index("V_BIGEMINY")
        self.assertEqual(r["membership"][:5,k].tolist(),[1]*5)
        self.assertEqual(r["target"][6],-2)
        self.assertFalse(r["known"][6])
        # Scored unmatched also masked, not negative/normal.
        a["valid"][896]=True;t,y,m,s=supervision(a,r["centers"],r["ids"])
        self.assertEqual(t[6],-1);self.assertFalse(m[6])

    def test_mask_not_used_operationally(self):
        a,r=self.fixture();e=np.ones((len(r["ids"]),len(KINDS)),np.float32)
        signal,_,_=pattern_evidence(a,r["centers"],r["ids"],r["p"],e,False)
        a["valid"][:]=False
        other,_,_=pattern_evidence(a,r["centers"],r["ids"],r["p"],e,False)
        self.assertEqual(signal,other)
        self.assertTrue(signal and all(x["membership_score"]==1.0 for x in signal))

    def test_padded_windows(self):
        _,r=self.fixture()
        pack,ix=tensors({"a":r,"b":r},CFG)
        self.assertEqual(len(ix),2);self.assertEqual(pack[0].shape,(2,128,D))
        self.assertTrue(pack[5][:,:8].all());self.assertFalse(pack[5][:,8:].any())
        self.assertTrue((pack[2][:,8:]==-1).all());self.assertFalse(pack[4][:,8:].any())

    def test_baseline_and_gate_counts(self):
        a,r=self.fixture();active=np.ones(K,bool)
        e=np.zeros((len(r["ids"]),len(KINDS)),np.float32)
        rep=evaluate({"a":a},{"a":r},{"a":(r["p"],e)},active,[0.,.5])
        self.assertGreater(rep["pattern_thresholds"]["0.0"]["micro"]["tp"],0)
        self.assertEqual(rep["pattern_thresholds"]["0.5"]["micro"]["candidate_events"],0)

    def test_selection_guard(self):
        a,r=self.fixture();p=r["p"];active=np.ones(K,bool)
        base=evaluate({"a":a},{"a":r},{"a":(p,None)},active,[0.])
        report=copy.deepcopy(base)
        baseline=base["pattern_thresholds"]["0.0"]["micro"]
        baseline["f1"]=.5;baseline["recall"]=.6
        report["pattern_thresholds"]["0.0"]["micro"]["f1"]=.7
        report["pattern_thresholds"]["0.0"]["micro"]["recall"]=.7
        # No S reference in fixture: guard rejects missing support.
        pick=choose({"frozen_m8a":base,"joint":report},CFG)
        self.assertEqual(pick["selected"]["variant"],"frozen_m8a")
        for r in [base,report]:r["cascade"]["classes"]["per_class"]["S"]["f1"]=.6
        pick=choose({"frozen_m8a":base,"joint":report},CFG)
        self.assertEqual(pick["selected"]["variant"],"joint")
        report["cascade"]["classes"]["per_class"]["V"]["f1"]=.1
        self.assertEqual(choose({"frozen_m8a":base,"joint":report},CFG)["selected"]["variant"],"frozen_m8a")

    def test_model_optional(self):
        try:import torch
        except ImportError:self.skipTest("PyTorch unavailable")
        from ecg_core.models.sequence import SequenceHeads
        model=SequenceHeads()
        x=torch.randn(2,128,D);p=torch.softmax(torch.randn(2,128,K),-1)
        m=torch.ones(2,128,dtype=torch.bool);active=torch.ones(K,dtype=torch.bool)
        q,e=model(x,p,m,active)
        self.assertEqual(q.shape,(2,128,K));self.assertEqual(e.shape,(2,128,len(KINDS)))
        self.assertTrue(torch.allclose(torch.softmax(q,-1),p,atol=1e-6))
        (q.mean()+e.mean()).backward()


if __name__=="__main__":unittest.main()
