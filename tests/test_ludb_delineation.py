import unittest
from types import SimpleNamespace
import numpy as np
from ecg_core.data.ludb_delineation import parse_triplets,split_records,read_record

class TestLudbDelineation(unittest.TestCase):
    def test_triplets_native(self):
        raw,waves,bad=parse_triplets([1,2,3,10,11,15,18,20,25],
                                    ["(","p",")","(","N",")","(","t",")"],30)
        self.assertEqual(len(raw),9)
        self.assertEqual([x["wave"] for x in waves],["P","QRS","T"])
        self.assertEqual(waves[1]["offset_sample"],15)
        self.assertEqual(waves[1]["end_sample_exclusive"],16)
        self.assertEqual(bad,[])
    def test_missing_markers_not_imputed(self):
        raw,w,bad=parse_triplets([1,2,4,5,6],["(","p","(","N",")"],10)
        self.assertEqual([x["wave"] for x in w],["QRS"]);self.assertEqual(bad,[0,1])
        self.assertEqual(len(raw),3*len(w)+len(bad))
    def test_invalid_coordinates(self):
        with self.assertRaises(ValueError):parse_triplets([5,4,6],["(","N",")"],10)
        with self.assertRaises(ValueError):parse_triplets([1,2,10],["(","N",")"],10)
    def test_empty_is_unknown(self):
        self.assertEqual(parse_triplets([],[],10),([],[],[]))
    def test_fixed_groups(self):
        ids=list(map(str,range(1,201)));counts=dict(train=140,validation=30,test=30)
        a=split_records(ids,"frozen",counts);b=split_records(ids[::-1],"frozen",counts)
        self.assertEqual(a,b);self.assertEqual(len(a),200)
        self.assertEqual(sum(v=="validation" for v in a.values()),30)
    def test_read_only_selected_channel_version(self):
        class Fake:
            def rdheader(self,*a,**kw):
                return SimpleNamespace(sig_name=["i","ii"],fs=500,sig_len=5000,comments=["not persisted"])
            def rdrecord(self,*a,**kw):
                assert kw["channels"]==[1];return SimpleNamespace(sig_name=["ii"],fs=500,units=["mV"],p_signal=np.zeros((5000,1)))
            def rdann(self,rid,ext,**kw):
                assert ext=="ii";return SimpleNamespace(sample=np.array([10,15,20]),symbol=["(","N",")"])
        cfg=dict(pn_dir="ludb/1.0.1/data",lead="ii",annotation_extension="ii",source_fs_hz=500,source_samples=5000)
        signal,meta=read_record("1",cfg,Fake())
        self.assertEqual(signal.shape,(5000,));self.assertEqual(meta["annotation_status"],"complete_triplets")
        self.assertNotIn("comments",meta)

if __name__=="__main__":unittest.main()
