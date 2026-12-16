import json,unittest
from pathlib import Path
import numpy as np
from ecg_core.data.beat import rr_features,extract_record,validate_config
from ecg_core.data.labels import BEAT_CLASSES
from ecg_core.evaluation.beat import classification_metrics,cascade_scores,aggregate_cascade
from ecg_core.models.beat_baseline import features,fit_baseline,baseline_probabilities

CONFIG=Path(__file__).resolve().parents[1]/"configs/m2_beat.json"
def cfg():return json.loads(CONFIG.read_text())

class BeatInputTests(unittest.TestCase):
    def test_rr_missing_at_edges_and_no_cross_gap(self):
        mask=np.ones(2000,dtype=bool);mask[600:710]=False
        p=np.array([100,460,820,1180])
        r=rr_features(p,mask)
        self.assertEqual(r.shape,(4,8))
        self.assertEqual(r[0,5],0);self.assertEqual(r[0,6],1)
        self.assertEqual(r[1,6],0);self.assertEqual(r[2,5],0)
        self.assertAlmostEqual(r[0,1],1);self.assertAlmostEqual(r[2,1],1)
        self.assertEqual(r[-1,6],0)
    def test_rr_empty_and_duplicate_rejected(self):
        self.assertEqual(rr_features([],np.ones(100,dtype=bool)).shape,(0,8))
        with self.assertRaises(ValueError):rr_features([10,10],np.ones(100,dtype=bool))
    def test_reference_shape_and_preserve_centre(self):
        c=cfg();validate_config(c)
        a={"raw":np.zeros(3600,dtype=np.float32),"work":np.arange(2500,dtype=np.float32),
           "valid":np.ones(3600,dtype=bool),"work_valid":np.ones(2500,dtype=bool)}
        a["valid"][720]=False
        m={"record_id":"100","patient_group":"mitdb:100","split":"train","lead":"MLII"}
        x,rr,y,rows,ex=extract_record(a,m,[10,360,720,1080],c,["N","S","V","P"])
        self.assertEqual(x.shape,(2,200));self.assertEqual(y.tolist(),[1,4])
        self.assertEqual(rows[0]["source_sample"],360);self.assertEqual(rows[0]["work_centre"],250)
        self.assertEqual(x[0,90],250)
        self.assertEqual(ex,{"masked_centre":1,"incomplete_crop":1})
        self.assertTrue(rows[0]["reference_centered"])
        _,_,y,pred,_=extract_record(a,m,[360,1080],c)
        self.assertIsNone(y);self.assertFalse(pred[0]["reference_centered"])
    def test_unrecognized_label_rejected(self):
        a={"raw":np.zeros(3600),"work":np.zeros(2500),"valid":np.ones(3600,dtype=bool),"work_valid":np.ones(2500,dtype=bool)}
        m={"record_id":"100","patient_group":"mitdb:100","split":"train","lead":"MLII"}
        with self.assertRaises(ValueError):extract_record(a,m,[360],cfg(),["?"])

class BeatMetricsTests(unittest.TestCase):
    def test_unsupported_class_explicit_not_fabricated(self):
        active=[True,True,True,False,False,False]
        r=classification_metrics([0,1,2,4],[0,1,0,0],active)
        self.assertEqual(r["unsupported_reference_classes"],["P"])
        self.assertEqual(r["per_class"]["P"]["recall"],0)
        self.assertIsNone(r["macro_f1_all_6"])
        with self.assertRaises(ValueError):classification_metrics([0],[4],active)
    def test_cascade_misclassification_plus_location_errors(self):
        record={"ref":np.array([100,200,300]),"labels":np.array(["N","V","S"]),
                "valid":np.ones(500,dtype=bool)}
        r=cascade_scores(record,[101,201,400],[0,0,2],[True]*6,50)
        m=aggregate_cascade([r],[True]*6)
        self.assertEqual((m["location_tp"],m["location_fp"],m["location_fn"]),(2,1,1))
        self.assertEqual(m["end_to_end"]["per_class"]["N"]["tp"],1)
        self.assertEqual(m["end_to_end"]["per_class"]["N"]["fp"],1)
        self.assertEqual(m["end_to_end"]["per_class"]["V"]["fn"],1)
        self.assertEqual(m["end_to_end"]["per_class"]["S"]["fn"],1)
        self.assertEqual(m["end_to_end"]["per_class"]["V"]["fp"],1)
    def test_baseline_partial_class_order(self):
        try:import sklearn
        except ImportError:self.skipTest("sklearn not available")
        rng=np.random.default_rng(8)
        wave=rng.normal(size=(16,200));rr=rng.normal(size=(16,8));y=np.array([0]*8+[2]*8)
        self.assertEqual(features(wave,rr).shape,(16,52))
        p=baseline_probabilities(fit_baseline(wave,rr,y,1),wave,rr)
        self.assertEqual(p.shape,(16,6));self.assertTrue(np.allclose(p.sum(axis=1),1))
        self.assertTrue((p[:,[1,3,4,5]]==0).all())
    def test_frozen_detectors_cascade_reproduces_counts(self):
        import tempfile
        from unittest.mock import patch
        from ecg_core.training.beat import evaluate_cascade
        a={"raw":np.zeros(3600,dtype=np.float32),"work":np.zeros(2500,dtype=np.float32),
           "valid":np.ones(3600,dtype=bool),"work_valid":np.ones(2500,dtype=bool),
           "ref":np.array([360,720]),"labels":np.array(["N","V"])}
        records={rid:(a,{"record_id":rid,"patient_group":rid,"split":split,"lead":"MLII"})
                 for split,rid in (("validation","101"),("test","102"))}
        pred={split:{"xqrs":{rid:[360,720]},"neural":{rid:[360]}} for split,rid in (("validation","101"),("test","102"))}
        metrics={m:{s:{"50":{"aggregate":{"tp":2 if m=="xqrs" else 1,"fp":0,"fn":0 if m=="xqrs" else 1}}}
                    for s in ("validation","test")} for m in ("xqrs","neural")}
        def fake(*args):
            count=len(args[2]);prob=np.zeros((count,6));prob[:,0]=1
            return prob,np.zeros((count,128))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);(d/"predictions.json").write_text(json.dumps(pred));(d/"metrics.json").write_text(json.dumps(metrics))
            with patch("ecg_core.training.beat.infer",side_effect=fake):
                result,_=evaluate_cascade(None,None,records,d,None,[True]*6,cfg(),"cpu")
                self.assertEqual(result["xqrs"]["test"]["overall"]["location_tp"],2)
                self.assertEqual(result["neural"]["test"]["overall"]["location_fn"],1)
                self.assertEqual(result["xqrs"]["test"]["by_subject"]["102"]["end_to_end"]["per_class"]["V"]["fn"],1)
                metrics["neural"]["test"]["50"]["aggregate"]["fn"]=0
                (d/"metrics.json").write_text(json.dumps(metrics))
                with self.assertRaisesRegex(ValueError,"do not reproduce"):
                    evaluate_cascade(None,None,records,d,None,[True]*6,cfg(),"cpu")
    def test_h2_identity_rejects_wrong_dataset(self):
        import tempfile
        from ecg_core.training.beat import check_h2_run
        from ecg_core.data.butqdb import hash_file
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"data";r=Path(tmp)/"run";d.mkdir();r.mkdir()
            (d/"manifest.json").write_text("{}");(r/"predictions.json").write_text("{}")
            manifest={"data_sha256":"data","split_sha256":"split"}
            metrics={"status":"passed","purpose":"h2_qrs_research_pilot","dataset_manifest_sha256":hash_file(d/"manifest.json"),
                     "data_sha256":"data","split_sha256":"split","git_commit":"test","model_version":"h2","best_epoch":1,"best_threshold":.7}
            (r/"metrics.json").write_text(json.dumps(metrics))
            self.assertEqual(check_h2_run(r,d,manifest)["threshold"],.7)
            (d/"manifest.json").write_text('{"other":1}')
            with self.assertRaisesRegex(ValueError,"does not match"):
                check_h2_run(r,d,manifest)
    def test_model_forward_backward_when_torch_available(self):
        try:import torch
        except ImportError:self.skipTest("Torch unavailable locally")
        from ecg_core.models.beat import H4BeatNet,active_logits
        model=H4BeatNet(8);out=model(torch.randn(4,1,200),torch.randn(4,8))
        self.assertEqual(out["embedding"].shape,(4,128));self.assertEqual(out["logits"].shape,(4,6))
        active=torch.tensor([True,True,True,False,False,False])
        loss=torch.nn.functional.cross_entropy(active_logits(out["logits"],active),torch.tensor([0,1,2,0]))
        loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

if __name__=="__main__":unittest.main()
