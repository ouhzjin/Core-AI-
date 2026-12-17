import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ecg_core.data.labels import BEAT_CLASSES, mitdb_patient_group
from ecg_core.evaluation.beat import classification_metrics
from ecg_core.training import h4_long_upgrade as up

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/"configs/m5_h4_upgrade.json").read_text())
H2=json.loads((ROOT/"configs/m1_qrs.json").read_text())
H4=json.loads((ROOT/"configs/m2_beat.json").read_text())


class H4LongUpgradeTests(unittest.TestCase):
    def test_selection_absent_class_guard(self):
        up.validate(CFG)
        active=np.ones(6,dtype=bool)
        y=np.array([0,0,1,2]);p=np.array([0,0,0,2])
        m=classification_metrics(y,p,active)
        self.assertAlmostEqual(up.selection_score(m),(0.8+0+1)/3)
        with self.assertRaises(ValueError):
            up.selection_score(classification_metrics(y[:2],p[:2],active))

    def test_weights_sampling_and_augmentation(self):
        y=np.array([0]*1000+[1]*100+[2]*10)
        counts,active,w=up.weights_for(y,8)
        self.assertEqual(counts.tolist(),[1000,100,10,0,0,0])
        self.assertEqual(active.tolist(),[True,True,True,False,False,False])
        self.assertEqual(w.tolist()[2],8)
        a=up.epoch_indices(y,w,"weighted_ce",np.random.default_rng(5),300)
        self.assertEqual(len(set(a)),300)
        b=up.epoch_indices(y,w,"balanced_augmented",np.random.default_rng(5),10000)
        self.assertGreater(np.mean(y[b]==2),np.mean(y==2))
        self.assertTrue(np.array_equal(b,up.epoch_indices(y,w,"balanced_augmented",np.random.default_rng(5),10000)))
        x=np.ones((5,200),dtype=np.float32);rr=np.ones((5,8),dtype=np.float32)
        z,r=up.augment(x,rr,np.random.default_rng(3))
        self.assertEqual(z.dtype,np.float32);self.assertTrue(np.all(x==1));self.assertIs(r,rr)
        self.assertFalse(np.array_equal(x,z))
        with self.assertRaises(ValueError):up.weights_for(np.array([0,1]),8)

    def test_full_dataset_inventory_and_mask(self):
        # Fake public source; exercise the actual crop/metadata/split path without WFDB.
        def reader(r,cfg):
            self.assertEqual(cfg["seconds_per_record"],1800)
            raw=np.zeros(648000,np.float32);work=np.zeros(450000,np.float32)
            ref=np.array([360,720,1080],dtype=np.int64)
            mask=np.ones(len(raw),bool); mask[360]=False
            rec=dict(raw=raw,work=work,ref=ref,labels=np.array(["N","S","V"]),
                     valid=mask,work_valid=np.ones(len(work),bool))
            return rec,dict(record_id=r,patient_group=mitdb_patient_group(r),source_fs_hz=360,lead="MLII")
        records=("100","102","101")
        with TemporaryDirectory() as tmp, patch.object(up.mitdb_qrs,"RECORDS",records),patch.object(
                up.mitdb_qrs,"validate_config",return_value={"100":"train","102":"validation","101":"test"}):
            parts,manifest=up.build_dataset(CFG,H2,H4,Path(tmp),reader)
            for s,data in parts.items():
                self.assertEqual(data["y"].tolist(),[1,2])
                self.assertTrue(np.array_equal(data["source_sample"],[720,1080]))
                with np.load(Path(tmp)/f"dataset_{s}.npz",allow_pickle=False) as npz:
                    self.assertTrue(np.array_equal(npz["x"],data["x"]))
            self.assertEqual(manifest["status"],"complete")
            self.assertTrue(all(v["exclusions"]["masked_centre"]==1 for v in manifest["records"]))

    def test_pooled_counts(self):
        from ecg_core.training.long_cascade import score_cascade,coarse_stats,record_patterns
        ref={100:"N",200:"V",300:"V",400:"N"}
        rows=[dict(source_sample=p,class_label=c,class_probabilities=[float(x==c) for x in BEAT_CLASSES]) for p,c in ref.items()]
        active=np.ones(6,bool)
        score,match=score_cascade(ref,rows,257,50,active)
        cfg=dict(pattern_rule=dict(source_fs_hz=257,max_adjacent_rr_seconds=3.,min_periodic_anchors=3),pattern_score_gates=[0.,.7])
        pat=record_patterns(ref,rows,match,500,cfg)
        v=dict(scores=score,statistics=coarse_stats(ref,rows,257),pattern_counts={t:a["counts"] for t,a in pat.items()})
        out=up.pooled([dict(methods={"h3_guarded":v})],active,"h3_guarded")
        self.assertEqual(out["classification"]["micro_f1"],1.)
        self.assertEqual(out["count_errors"]["V"]["mean_absolute_record_error"],0)
        self.assertEqual(out["pattern_proxy"]["0.0"]["micro"]["f1"],1.)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch unavailable")
    def test_torch_training_variant_smoke(self):
        import torch
        from ecg_core.models.beat import H4BeatNet
        torch.set_num_threads(1)
        rng=np.random.default_rng(1)
        y=np.repeat(np.arange(3),4)
        data=dict(x=rng.normal(size=(12,200)).astype(np.float32),rr=np.zeros((12,8),np.float32),
                  y=y,patient_group=np.full(12,"test-group"))
        _,active,w=up.weights_for(y,8.)
        cfg=dict(CFG,epochs_per_variant=1,batch_size=6,draws_per_epoch=12)
        with TemporaryDirectory() as tmp:
            for v in up.VARIANTS:
                _,row=up.fit_variant(torch,H4BeatNet(8,128),data,data,active,w,cfg,torch.device("cpu"),v,Path(tmp),{})
                self.assertEqual(row["best_epoch"],1)
                self.assertTrue((Path(tmp)/f"{v}_best.pt").is_file())


if __name__=="__main__":unittest.main()
