import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecg_core.data.butqdb import (Interval, RECORDS, CLASS_NAMES, parse_consensus_csv,
                                 select_blocks, validate_split, subject_id,
                                 resample_window, prepare_dataset, load_dataset)
from ecg_core.evaluation.quality import quality_metrics, by_subject
from ecg_core.models.quality_sqi import sqi_features, FEATURE_NAMES

CONFIG = Path(__file__).resolve().parents[1]/"configs/m1_quality.json"


class QualityDataTests(unittest.TestCase):
    def test_mapped_endpoints_and_unannotated(self):
        # Source includes endpoints, successive segments, and optional missing rows.
        csv = "1,8000,1,1,8000,1,1,8000,1,1,8000,1\n"
        csv += "8001,16000,0,8001,16000,0,8001,16000,0,8001,16000,0\n"
        csv += "16001,24000,3,16001,24000,3,16001,24000,3,16001,24000,3\n"
        csv += "24001,30000,1,24001,30000,1,24001,30000,1,NaN,NaN,NaN\n"
        intervals=parse_consensus_csv(csv)
        self.assertEqual(intervals,[Interval(0,8000,1),Interval(8000,16000,0),Interval(16000,24000,3)])
        blocks=select_blocks(intervals,8000,4,8,42)
        self.assertEqual([(b.start,b.end,b.quality) for b in blocks],[(0,8000,1),(16000,24000,3)])

    def test_reject_partial_consensus_and_overlap(self):
        with self.assertRaises(ValueError): parse_consensus_csv("1,2,3,1,2,3,1,2,3,1,,2")
        with self.assertRaises(ValueError): parse_consensus_csv("1,9,2,1,9,2,1,9,2,1,9,2\n1,9,2,1,9,2,1,9,2,9,16,3")
        with self.assertRaises(ValueError): parse_consensus_csv("1,2,3,1,2,3,1,2,3,0,9,1")

    def test_adjacent_same_class_merges(self):
        rows="1,2,1,1,2,1,1,2,1,1,4000,1\n1,2,1,1,2,1,1,2,1,4001,8000,1"
        self.assertEqual(parse_consensus_csv(rows),[Interval(0,8000,1)])

    def test_mixed_windows_excluded(self):
        i=[Interval(0,7000,1),Interval(7000,10000,2),Interval(10000,24000,3)]
        b=select_blocks(i,8000,4,8,7)
        self.assertEqual([(v.start,v.end,v.quality) for v in b],[(16000,24000,3)])

    def test_bounded_deterministic_nonoverlap(self):
        intervals=[Interval(0,8_000_000,1),Interval(8_000_000,16_000_000,2)]
        a=select_blocks(intervals,8000,4,8,123)
        self.assertEqual(a,select_blocks(intervals,8000,4,8,123))
        self.assertEqual(len(a),8)
        self.assertTrue(all(b.end-b.start<=64000 for b in a))
        self.assertTrue(all(l.end<=r.start for l,r in zip(a,a[1:])))

    def test_patient_groups_no_leakage(self):
        c=json.loads(CONFIG.read_text())
        mapping=validate_split(c)
        self.assertEqual(len(mapping),15)
        self.assertEqual(mapping[subject_id("100001")],mapping[subject_id("100002")])
        self.assertEqual(mapping[subject_id("103001")],mapping[subject_id("103003")])
        c["subject_split"]["test"].append("100")
        with self.assertRaises(ValueError): validate_split(c)

    def test_resample_and_missing(self):
        t=np.arange(8000)/1000
        x=resample_window(np.sin(2*np.pi*7*t))
        self.assertEqual(x.shape,(2000,))
        self.assertEqual(x.dtype,np.float32)
        self.assertGreater(np.max(x),.9)
        v=np.zeros(8000);v[50]=np.nan
        with self.assertRaises(ValueError): resample_window(v)

    def test_cache_end_to_end_mock_source(self):
        c=json.loads(CONFIG.read_text())
        c["max_blocks_per_record_class"]=1
        c["max_windows_per_block"]=1
        ints=[Interval(0,8000,1),Interval(8000,16000,2),Interval(16000,24000,3)]
        head=SimpleNamespace(sig_len=24000,units=["uV"],sig_name=["ECG"])
        def block(rid,b,h): return np.sin(2*np.pi*np.arange(b.end-b.start)/1000)
        with tempfile.TemporaryDirectory() as temp, patch("ecg_core.data.butqdb.fetch_annotations",return_value=(ints,"fake_sha")), patch("ecg_core.data.butqdb.read_header",return_value=head), patch("ecg_core.data.butqdb.read_block",side_effect=block):
            path=Path(temp)/"dataset"
            m=prepare_dataset(c,path,"synthetic-test",{})
            x,rows,manifest=load_dataset(path)
            self.assertEqual(x.shape,(len(RECORDS)*3,2000))
            self.assertEqual(len(rows),54)
            self.assertEqual(m["split_summary"],manifest["split_summary"])
            # Tamper with manifest: source window must not cross patient split.
            m["windows"][0]["split"]="test"
            (path/"manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError): load_dataset(path)


class QualityMetricsTests(unittest.TestCase):
    def test_metrics_and_poor_false_accept(self):
        report=quality_metrics([0,1,2,2],[0,1,1,2])
        self.assertAlmostEqual(report["accuracy"],.75)
        self.assertAlmostEqual(report["poor_as_class1_or_2_rate"],.5)
        self.assertEqual(report["confusion_matrix"],[[1,0,0],[0,1,0],[0,1,1]])
        self.assertIsNotNone(report["macro_f1_all_3"])

    def test_absent_class_is_explicit(self):
        r=quality_metrics([0,1],[0,1])
        self.assertEqual(r["missing_reference_classes"],[3])
        self.assertIsNone(r["macro_f1_all_3"])
        self.assertIsNone(r["poor_as_class1_or_2_rate"])
        self.assertEqual(r["macro_f1_reference_present"],1.0)

    def test_subject_metrics(self):
        r=by_subject([0,2],[0,1],[{"patient_group":"a"},{"patient_group":"b"}])
        self.assertEqual(r["a"]["accuracy"],1.)
        self.assertEqual(r["b"]["poor_as_class1_or_2_rate"],1.)

    def test_sqi_flat_and_periodic(self):
        flat=sqi_features(np.zeros(2000))
        pulse=sqi_features(np.sin(2*np.pi*10*np.arange(2000)/250))
        self.assertEqual(len(flat),len(FEATURE_NAMES))
        self.assertTrue(np.isfinite(flat).all() and np.isfinite(pulse).all())
        self.assertEqual(flat[7],1.)
        self.assertGreater(pulse[10],.9)

    def test_sqi_baseline_fit_and_export_when_sklearn_available(self):
        try:
            import sklearn
        except ImportError:
            self.skipTest("scikit-learn unavailable")
        from ecg_core.models.quality_sqi import fit_baseline, export_baseline, features
        t=np.arange(2000)/250
        x=np.stack([np.sin(2*np.pi*f*t) for f in (5,7,12,15,50,60)])
        y=np.array([0,0,1,1,2,2])
        model=fit_baseline(x,y)
        p=model.predict_proba(features(x))
        self.assertEqual(p.shape,(6,3))
        self.assertTrue(np.allclose(p.sum(axis=1),1))
        w=export_baseline(model)
        self.assertEqual(w["class_indices"],[0,1,2])
        self.assertEqual(len(w["mean"]),len(FEATURE_NAMES))

    def test_neural_forward_backward_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable; this test runs in Colab")
        from ecg_core.models.quality import H1QualityNet
        model=H1QualityNet(8)
        x=torch.randn(3,1,2000)
        logits=model(x)
        self.assertEqual(tuple(logits.shape),(3,len(CLASS_NAMES)))
        loss=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1,2]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__=="__main__":
    unittest.main()
