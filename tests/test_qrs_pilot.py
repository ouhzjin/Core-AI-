import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ecg_core.data.mitdb_qrs import (validate_config,group,build_reference,make_work,
                                     source_to_work,work_to_source,prepare_dataset,load_dataset)
from ecg_core.evaluation.qrs_pilot import window_starts,stitch_probabilities,decode_qrs,score_record,aggregate,evaluate
from ecg_core.evaluation.qrs import summarize

CONFIG=Path(__file__).resolve().parents[1]/"configs/m1_qrs.json"

def cfg(): return json.loads(CONFIG.read_text())


class QRSDataTests(unittest.TestCase):
    def test_group_split_and_m0_quarantine(self):
        c=cfg();m=validate_config(c)
        self.assertEqual(len(m),46)
        self.assertEqual(group("201"),group("202"))
        self.assertTrue(all(m[group(r)]=="train" for r in ("100","105","119","200")))
        c["subject_split"]["test"].append("100")
        with self.assertRaises(ValueError): validate_config(c)

    def test_source_work_round_trip(self):
        n=np.arange(108000)
        self.assertLessEqual(np.max(np.abs(work_to_source(source_to_work(n))-n)),1)
        self.assertEqual(source_to_work([0,360,720]).tolist(),[0,250,500])

    def test_reference_and_gaps(self):
        ref,labels,valid,ignored=build_reference([100,500,900,1000,1200,1500,1700,1800,2000,2500,3000,3200],
                ["N","V","x","|","A","[","!","N","]","/","?","Q"],3600,cfg())
        self.assertEqual(ref.tolist(),[100,500,1200,1800,2500,3200])
        self.assertEqual(labels.tolist(),["N","V","S","N","P","U"])
        self.assertFalse(valid[100]);self.assertTrue(valid[500]);self.assertFalse(valid[1000])
        self.assertFalse(valid[1800]);self.assertFalse(valid[3000]);self.assertTrue(valid[2500])
        self.assertIn("|",ignored);self.assertIn("?",ignored)

    def test_unfinished_flutter_excluded(self):
        _,_,v,_=build_reference([500,700],["[","!"],3600,cfg())
        self.assertFalse(v[3500]);self.assertFalse(v[2000]);self.assertTrue(v[250])

    def test_dense_work_targets_and_missing(self):
        raw=np.sin(2*np.pi*np.arange(3600)/360).astype(np.float32)
        ref=np.array([360,720],dtype=np.int64);valid=np.ones(3600,dtype=bool);valid[700:741]=False
        work,y,mask=make_work(raw,ref,valid,cfg())
        self.assertEqual(work.shape,(2500,));self.assertTrue(y[250]);self.assertFalse(mask[500])
        self.assertFalse(y[500]);self.assertFalse(y[~mask].any())
        raw[8]=np.nan
        with self.assertRaises(ValueError): make_work(raw,ref,valid,cfg())

    def test_fake_cache_and_integrity(self):
        c=cfg();c["subject_split"]={"train":["100"],"validation":["101"],"test":["102"]}
        def fake(rid,conf):
            n=108000;w=75000
            a={"raw":np.zeros(n,dtype=np.float32),"work":np.zeros(w,dtype=np.float32),
               "ref":np.array([360],dtype=np.int64),"labels":np.array(["N"]),"valid":np.ones(n,dtype=bool),
               "target":np.zeros(w,dtype=np.uint8),"work_valid":np.ones(w,dtype=bool)}
            row={"record_id":rid,"patient_group":"mitdb:"+rid,"lead":"MLII","source_unit":"mV","work_unit":"mV",
                 "source_fs_hz":360,"source_start":0,"source_end_exclusive":n,"work_fs_hz":250,
                 "work_samples":w,"reference_beats":1,"scored_reference_beats":1,"unscored_seconds":0}
            return a,row
        with tempfile.TemporaryDirectory() as temp,patch("ecg_core.data.mitdb_qrs.RECORDS",("100","101","102","207")),patch("ecg_core.data.mitdb_qrs.SMOKE",{"100"}),patch("ecg_core.data.mitdb_qrs.read_source",side_effect=fake):
            p=Path(temp)/"cache";manifest=prepare_dataset(c,p,"fake",{})
            data,m=load_dataset(p)
            self.assertEqual(len(data),3);self.assertEqual(manifest["summary"],m["summary"])
            m["records"][0]["split"]="test";(p/"manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError): load_dataset(p)


class QRSPilotMetricsTests(unittest.TestCase):
    def test_window_tail_and_overlap(self):
        self.assertEqual(window_starts(13,6,4),[0,4,7])
        p=stitch_probabilities(13,[0,4,7],[np.ones(6)*.4]*3)
        self.assertTrue(np.allclose(p,.4))
        with self.assertRaises(ValueError): stitch_probabilities(13,[0,7],[np.ones(6),np.ones(6)])

    def test_decoder_refractory_and_mapping(self):
        p=np.zeros(1000);p[250]=.9;p[260]=.7;p[500]=.8
        self.assertEqual(decode_qrs(p,.5,200,1440).tolist(),[360,720])

    def test_matching_cannot_cross_gap(self):
        valid=np.ones(100,dtype=bool);valid[11:14]=False
        result=score_record([10,50],[14,51],valid,50)
        self.assertEqual(result.pairs,((50,51),))
        self.assertEqual(result.misses,(10,));self.assertEqual(result.false_detections,(14,))

    def test_zero_reference_and_mask(self):
        valid=np.ones(100,dtype=bool);valid[20]=False
        result=score_record([20],[20],valid,50)
        r=summarize(result,360)
        self.assertIsNone(r["f1"])
        self.assertIsNone(aggregate([r])["ppv"])

    def test_aggregate_coverage_reference_class(self):
        a={"ref":np.array([10,50,80]),"valid":np.ones(100,dtype=bool),"labels":np.array(["N","V","N"])}
        row={"patient_group":"mitdb:100","lead":"MLII"}
        r=evaluate({"100":(a,row)},{"100":np.array([10,50,82])},50)
        self.assertEqual(r["aggregate"]["tp"],3);self.assertEqual(r["by_reference_beat_class"]["V"]["tp"],1)

    def test_torch_masked_loss_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable locally; test runs in Colab")
        from ecg_core.models.qrs import H2QRSNet,masked_qrs_loss
        model=H2QRSNet(8);x=torch.randn(2,1,400)
        logits=model(x);y=torch.zeros_like(logits);y[:,200]=1
        mask=torch.ones_like(y,dtype=torch.bool);mask[:,:20]=False
        loss=masked_qrs_loss(logits,y,mask,torch.tensor(5.))
        loss.backward()
        self.assertEqual(logits.shape,(2,400));self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__=="__main__": unittest.main()
