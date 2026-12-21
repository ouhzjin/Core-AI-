import importlib.util
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from ecg_core.data.beat_context import context_features, DIM
from ecg_core.training import h4_context_batch as b
from ecg_core.training.h3_batch import read

ROOT=Path(__file__).resolve().parents[1]
CFG=read(ROOT/"configs/m6_h4_context.json")
H4=read(ROOT/"configs/m2_beat.json")


class TestContextBatch(unittest.TestCase):
    def test_context_adjacency_and_record_scope(self):
        wave=np.sin(np.linspace(0,8,200)).astype("f4")
        x=np.tile(wave,(12,1));p=np.r_[np.arange(10)*360+360,360,720]
        r=np.array(["A"]*10+["B"]*2)
        rr=np.zeros((12,8),dtype="f4");rr[:,0:2]=1;rr[:,5:7]=1
        z=context_features(x,rr,p,r,360)
        self.assertEqual(z.shape,(12,DIM))
        self.assertTrue(np.all(z[[0,10],3]==0));self.assertTrue(np.all(z[[9,11],7]==0))
        self.assertTrue(np.all(z[:10,11]==1));self.assertTrue(np.all(z[10:,11]==0))
        self.assertAlmostEqual(float(z[1,8]),1.,places=5)
        # An unavailable crop blocks immediate neighbor evidence; no label inference.
        valid=np.ones(12,bool);valid[2]=False
        q=context_features(x,rr,p,r,360,valid)
        self.assertEqual(q[1,7],0);self.assertEqual(q[3,3],0);self.assertEqual(q[2,11],0)
        # Candidate RR mismatch (e.g. an omitted intermediate crop) blocks the edge.
        rr[1,1]=.5
        q=context_features(x,rr,p,r,360)
        self.assertEqual(q[1,7],0);self.assertEqual(q[2,3],0)
        with self.assertRaises(ValueError):
            context_features(x,rr,np.r_[p[:1],p[:1],p[2:]],r,360)

    def test_template_excludes_target_parity(self):
        rng=np.random.default_rng(2)
        x=rng.normal(size=(10,200)).astype("f4");p=np.arange(10)*360
        r=np.full(10,"A");rr=np.zeros((10,8),"f4")
        a=context_features(x,rr,p,r,360)
        # Modify a different beat of the same parity as target: its template evidence is unchanged.
        x[2]*=-100
        z=context_features(x,rr,p,r,360)
        np.testing.assert_allclose(a[0,8:13],z[0,8:13])
        np.testing.assert_array_equal(b.variant_context(z,"template")[:,:8],0)
        np.testing.assert_array_equal(b.variant_context(z,"local"),0)

    def test_group_fold_no_overlap_and_support(self):
        y=np.tile([0,1,2,0],9);g=np.repeat([f"g{i}" for i in range(9)],4)
        f,rows=b.group_folds(y,g,123)
        f2,_=b.group_folds(y,g,123)
        self.assertTrue(np.array_equal(f,f2))
        for j in range(3):
            self.assertFalse(set(g[f==j])&set(g[f!=j]))
            self.assertTrue(all(np.bincount(y[f==j],minlength=6)[:3]>0))
        self.assertEqual(sum(len(v["held_groups"]) for v in rows),9)
        with self.assertRaises(ValueError):b.group_folds(np.zeros_like(y),g,123)

    def test_paired_bootstrap(self):
        y=np.tile([0,1,2],5);g=np.repeat([f"g{i}" for i in range(5)],3)
        base=np.eye(6)[np.tile([0,0,2],5)];new=np.eye(6)[y]
        active=np.ones(6,bool)
        a={"local":{"pooled":b.report(y,base,active,g)},"context":{"pooled":b.report(y,new,active,g)}}
        r=b.patient_bootstrap(a,9,20)
        self.assertEqual(r["comparisons"]["context"]["valid_replicates"],20)
        self.assertAlmostEqual(r["comparisons"]["context"]["delta_vs_local"]["S"]["mean"],1.)
        self.assertAlmostEqual(r["comparisons"]["local"]["delta_vs_local"]["NSV_macro"]["mean"],0.)

    def test_mining_and_review_policy(self):
        y=np.array([0,0,1,2,0,2]);p=np.array([[.1,.8,.1,0,0,0],[.1,.1,.8,0,0,0],
            [.1,.8,.1,0,0,0],[.1,.8,.1,0,0,0],[.9,.05,.05,0,0,0],[.1,.1,.8,0,0,0]])
        hard,summary=b.mining_pool(y,p,2)
        self.assertEqual(summary["S"]["true_class_counts"][1],0)
        self.assertEqual(summary["V"]["true_class_counts"][2],0)
        counts,active,w=b.weights_for(y,8)
        ix,nh=b.train_indices(y,w,np.random.default_rng(1),6,hard,.5)
        self.assertEqual((len(ix),nh),(6,3))
        cfg=dict(CFG,gate_min_precision=.99,gate_min_recall=.99)
        policy=b.select_gate(y,p,cfg)
        self.assertIsNone(policy["gates"]["S"])
        q,mask=b.reject_mask(p,policy)
        self.assertTrue(np.all(q[:,3:]==0))
        self.assertTrue(mask[[0,2,3]].all())
        self.assertFalse(mask[4])
        self.assertFalse(policy["auto_confirm_allowed"])

    def test_review_referral_preserves_center(self):
        work=np.sin(np.arange(2000)/7).astype("f4");points=[0,257,514,771,1028]
        policy=dict(temperature=1.,gates={"S":None,"V":.8})
        def model(d):
            p=np.zeros((len(d["x"]),6));p[:,1]=.8;p[:,0]=.2;return p
        raw,review=b.classify_context(work,points,2056,257,H4,model,"test",policy)
        self.assertEqual([z["source_sample"] for z in raw],points)
        self.assertEqual([z["source_sample"] for z in review],points)
        self.assertEqual(raw[1]["class_label"],"S")
        self.assertIsNone(review[1]["class_label"])
        self.assertEqual(review[1]["original_class"],"S")
        self.assertEqual(review[0]["reason"],"incomplete_crop")
        self.assertFalse(review[1]["auto_confirm_allowed"])
        scores,_=b.score_cascade({257:"S",514:"N"},review,257,50,np.ones(6,bool))
        self.assertEqual(scores["unclassified"],len(points))
        self.assertEqual(scores["fn"][:2],[1,1])

    def test_mock_external_full_loop_preserves_centers(self):
        from ecg_core.data.butqdb import write_json,hash_file
        from ecg_core.training.long_cascade import coarse_stats
        x=np.sin(np.arange(2056)/7).astype("<f4")
        centers=[257,514,771,1028];ref={257:"N",514:"S",771:"V",1028:"N"}
        policy=dict(temperature=1.,gates={"S":None,"V":.8})
        active=np.ones(6,bool);cascade=read(ROOT/"configs/m5_long_cascade.json")
        with TemporaryDirectory() as tmp:
            p=Path(tmp);h3=p/"h3";prior=p/"prior";out=p/"out"
            for f in (h3,prior,out):f.mkdir()
            sig=hashlib.sha256(x.tobytes()).hexdigest()
            af="incart_record_I01.json";bf="upgrade_record_I01.json"
            a=dict(record_id="I01",source_samples=len(x),source_fs_hz=257,source_lead="II",
                signal_sha256=sig,raw_annotations=[dict(sample=k,symbol={"S":"A"}.get(v,v)) for k,v in ref.items()],
                reference_centers=centers,primary_centers=dict(guarded=centers))
            write_json(h3/af,a)
            beats=[dict(source_sample=k,class_label=v,class_probabilities=np.eye(6)[b.BEAT_CLASSES.index(v)].tolist()) for k,v in ref.items()]
            score,_=b.score_cascade(ref,beats,257,50,active)
            old=dict(beats=beats,scores=score,statistics=coarse_stats(ref,beats,257))
            write_json(prior/bf,dict(record_id="I01",signal_sha256=sig,methods={"h3_guarded":old,"oracle":old}))
            write_json(prior/"external_records.json",dict(records=[dict(record_id="I01",artifact=bf,sha256=hash_file(prior/bf))]))
            idx=dict(records=[dict(record_id="I01",artifact=af,sha256=hash_file(h3/af))])
            wf=SimpleNamespace(rdheader=lambda *args,**kwargs:SimpleNamespace(sig_name=["II"]),
                rdrecord=lambda *args,**kwargs:SimpleNamespace(fs=257,p_signal=x[:,None],units=["mV"]))
            def pred(torch,model,d,act,cfg,device,variant):
                p=np.zeros((len(d["x"]),6));p[:,1]=.9;p[:,0]=.1;return p
            with patch.dict(sys.modules,{"wfdb":wf}),patch.object(b,"infer",side_effect=pred):
                result,files=b.external(None,None,active,"context",CFG,dict(external=dict(pn_dir="mock")),H4,cascade,
                    h3,idx,prior,dict(external={}),policy,None,out)
            self.assertEqual(result["records"],1)
            self.assertEqual(result["modes"]["raw"]["h3_guarded"]["location"]["f1"],1)
            self.assertEqual(result["modes"]["review_gated"]["h3_guarded"]["unavailable"],len(centers))
            self.assertEqual(result["error_review"]["raw"]["worst_s_count_error"][0]["observed"],len(centers))
            self.assertTrue(all((out/f).is_file() for f in files))

    def test_stress_no_mutation(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(10,200)).astype("f4");rr=np.zeros((10,8),"f4")
        d=dict(x=x.copy(),rr=rr,source_sample=np.arange(10)*360,record_id=np.full(10,"A"),crop_valid_fraction=np.ones(10))
        for kind in CFG["stress"]:
            s=b.stress_data(d,kind,1)
            self.assertEqual(s["context"].shape,(10,DIM))
            self.assertTrue(np.isfinite(s["context"]).all())
            np.testing.assert_equal(d["x"],x)
        b.validate(CFG)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch unavailable")
    def test_torch_fit_infer_all_variants(self):
        import torch
        torch.set_num_threads(1)
        rng=np.random.default_rng(5);y=np.tile(np.arange(3),4)
        d=dict(x=rng.normal(size=(12,200)).astype("f4"),rr=np.zeros((12,8),"f4"),
               context=np.zeros((12,DIM),"f4"),y=y)
        cfg=dict(CFG,channels=8,batch_size=6,draws_per_epoch=12,hard_top_per_class=2)
        with TemporaryDirectory() as tmp:
            for v in b.VARIANTS:
                model,active=b.fit(torch,d,cfg,v,2,3,torch.device("cpu"),Path(tmp),v,{})
                p=b.infer(torch,model,d,active,cfg,torch.device("cpu"),v)
                self.assertEqual(p.shape,(12,6));self.assertTrue(np.all(p[:,3:]==0))
                self.assertTrue((Path(tmp)/f"{v}_last.pt").is_file())

if __name__=="__main__":unittest.main()
