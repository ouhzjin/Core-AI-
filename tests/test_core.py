import unittest
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from ecg_core.data.contracts import BeatAnnotation, RecordingWindow, SampleMap, to_mv, resample_contiguous
from ecg_core.data.labels import map_mitdb_symbol, mitdb_patient_group
from ecg_core.evaluation.qrs import match_beats, summarize


class LabelTests(unittest.TestCase):
    def test_original_source_classes(self):
        for source, target in [("N","N"),("L","N"),("A","S"),("a","S"),("V","V"),("E","V"),("f","P"),("Q","U")]:
            self.assertEqual(map_mitdb_symbol(source),target)

    def test_nonbeat_not_negative(self):
        for symbol in ["+","~","[","]","|","?",""]:
            self.assertIsNone(map_mitdb_symbol(symbol))

    def test_same_patient(self):
        self.assertEqual(mitdb_patient_group("201"), mitdb_patient_group("202"))
        self.assertNotEqual(mitdb_patient_group("100"), mitdb_patient_group("101"))


class TimebaseTests(unittest.TestCase):
    def test_units(self):
        np.testing.assert_allclose(to_mv(np.array([1,2]),"uV"),[.001,.002])
        np.testing.assert_allclose(to_mv(np.array([1,2]),"V"),[1000,2000])
        with self.assertRaises(ValueError): to_mv(np.array([1]), "unknown")

    def test_coordinate_mapping(self):
        m = SampleMap(360,250,100)
        self.assertEqual(m.source_to_target(100),0)
        self.assertEqual(m.source_to_target(460),250)
        self.assertEqual(m.target_to_source(250),460)

    def test_window_is_half_open(self):
        with self.assertRaises(ValueError):
            RecordingWindow("mitdb","1.0.0","100","mitdb:100",360,100,np.ones((1,360)),("MLII",),("mV",),(BeatAnnotation(460,"N","N"),),{})

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            RecordingWindow("mitdb","1.0.0","100","mitdb:100",360,0,np.array([[1.,np.nan]]),("MLII",),("mV",),(),{})

    def test_work_rate_shape(self):
        w=RecordingWindow("mitdb","1.0.0","100","mitdb:100",360,100,np.sin(np.linspace(0,6,360))[None,:],("MLII",),("mV",),(),{})
        x,m=resample_contiguous(w,250)
        self.assertEqual(x.shape,(1,250)); self.assertEqual(m.target_to_source(0),100)


class AdapterTests(unittest.TestCase):
    def test_bounded_public_read_and_explicit_reference_mapping(self):
        from ecg_core.data.wfdb_io import load_mitdb_window
        import unittest.mock as mock
        fake = SimpleNamespace(
            rdheader=mock.Mock(return_value=SimpleNamespace(fs=360, sig_len=1000, n_sig=2)),
            rdrecord=mock.Mock(return_value=SimpleNamespace(units=["uV"], sig_name=["MLII"], fs=360, p_signal=np.full((360,1),1000.0))),
            rdann=mock.Mock(return_value=SimpleNamespace(sample=[99,100,150,200,300,459,460], symbol=["N","N","+","V","Q","~","N"]))
        )
        with patch.dict(sys.modules, {"wfdb":fake}):
            window=load_mitdb_window("100", seconds=1, start_sample=100)
        self.assertEqual(window.signal_mv.shape,(1,360))
        self.assertEqual(window.end_sample,460)
        self.assertEqual([b.sample for b in window.beats],[100,200,300])
        self.assertEqual([b.label for b in window.beats],["N","V","U"])
        self.assertEqual(window.ignored_annotations,{"+":1,"~":1})
        np.testing.assert_allclose(window.signal_mv,1.0)
        self.assertEqual(fake.rdrecord.call_args.kwargs["sampto"],460)
        self.assertFalse(fake.rdann.call_args.kwargs["shift_samps"])

class QRSTests(unittest.TestCase):
    def test_detections_duplicates_and_misses(self):
        result=match_beats([100,200,300],[101,102,205,400],100,50)
        metrics=summarize(result,100)
        self.assertEqual((metrics["tp"],metrics["fp"],metrics["fn"]),(2,2,1))
        self.assertAlmostEqual(metrics["sensitivity"],2/3)
        self.assertEqual(metrics["ppv"],.5)

    def test_exact_window_boundary(self):
        s = summarize(match_beats([100],[115],100,150),100)
        self.assertEqual(s["tp"],1)

    def test_empty_is_undefined(self):
        s=summarize(match_beats([],[],250),250)
        self.assertIsNone(s["sensitivity"]); self.assertIsNone(s["ppv"]); self.assertIsNone(s["f1"])

    def test_no_match(self):
        s=summarize(match_beats([10],[200],100,100),100)
        self.assertEqual(s["f1"],0.0); self.assertIsNone(s["timing_mae_ms"])

    def test_invalid_index(self):
        with self.assertRaises(ValueError): match_beats([-1],[2],250)


if __name__ == "__main__":
    unittest.main()
