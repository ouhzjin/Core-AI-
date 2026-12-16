import json
from pathlib import Path
import tempfile
import types
import unittest
import numpy as np
from ecg_core.data.afdb_rhythm import (rhythm_intervals,select_blocks,validate_config,bad_signal,rr_features,prepare_dataset,load_dataset)
from ecg_core.evaluation.rhythm import score,report

CONFIG = json.loads((Path(__file__).parents[1]/"configs/m3_rhythm.json").read_text())

class TestRhythm(unittest.TestCase):
    def test_intervals(self):
        i=rhythm_intervals([1,2,10,20,30,40],["N","+","+","+","+","+"],
                           ["","(N","(AFIB","(AFL","(J","garbage"],50)
        self.assertEqual(i,[(0,2,"UNANNOTATED"),(2,10,"(N"),(10,20,"(AFIB"),(20,30,"(AFL"),(30,40,"(J"),(40,50,"garbage")])
        with self.assertRaises(ValueError):
            rhythm_intervals([1,1],["+","+"],["(N","(AFIB"],10)

    def test_grid(self):
        i=[(0,2,"UNANNOTATED"),(2,31,"(N"),(31,70,"(AFIB"),(70,90,"(AFL")]
        b,e=select_blocks(i,10,2,2)
        self.assertEqual(b,[(10,30,0,"(N"),(40,60,1,"(AFIB"),(60,70,1,"(AFIB")])
        self.assertEqual(e,{"0":2,"1":3})
        b,e=select_blocks([(0,10000,"(AFIB")],10,4,10)
        self.assertEqual(len(b),10)
        self.assertEqual(b[-1][1],10000)

    def test_split(self):
        validate_config(CONFIG)
        c=json.loads(json.dumps(CONFIG));c["split_groups"]["train"][0]=c["split_groups"]["test"][0]
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_signal_rr(self):
        x=np.sin(np.arange(7500,dtype=float)/10)
        self.assertIsNone(bad_signal(x,250))
        x[100:225]=0
        self.assertEqual(bad_signal(x,250),"flat_0p5s")
        x[0]=np.nan
        self.assertEqual(bad_signal(x,250),"nonfinite")
        f,s=rr_features(np.zeros(7500),250,lambda x,fs:np.arange(0,7500,250))
        self.assertEqual(s,"valid")
        self.assertAlmostEqual(float(f[1]),1)
        self.assertAlmostEqual(float(f[5]),0)
        f,s=rr_features(np.zeros(7500),250,lambda x,fs:np.array([1,2]))
        self.assertEqual(s,"insufficient_rr");self.assertEqual(f[-1],0)
        f,s=rr_features(np.zeros(7500),250,lambda x,fs:np.array([1,1]))
        self.assertEqual(s,"invalid_detector_output")
        def fail(x,fs): raise ValueError("synthetic")
        self.assertEqual(rr_features(np.zeros(7500),250,fail)[1],"detector_error")

    def test_scores(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.6,.7,.6])
        a=score(y,p)
        self.assertEqual((a["tp"],a["fp"],a["fn"],a["tn"]),(2,1,0,1))
        self.assertAlmostEqual(a["macro_f1"],(.8+2/3)/2)
        self.assertIsNone(score([1],[.8])["macro_f1"])
        self.assertIsNone(score([],[])["auroc"])
        rows=[{"record_id":"a","label":int(t),"rr_status":"valid"} for t in y]
        self.assertEqual(report(y,p,rows)["rr_valid_windows"],4)
        rows[0]["label"]=1
        with self.assertRaises(ValueError):report(y,p,rows)

    def test_mocked_bounded_cache(self):
        h=types.SimpleNamespace(fs=250,n_sig=2,sig_len=30000,sig_name=["ECG1","ECG2"],units=["mV","mV"])
        a=types.SimpleNamespace(sample=np.array([0,15000]),symbol=["+","+"],aux_note=["(N","(AFIB"])
        calls=[]
        def read(rid,pn_dir,sampfrom,sampto,channels,physical):
            calls.append((rid,sampfrom,sampto))
            self.assertLessEqual(sampto-sampfrom,30000)
            self.assertEqual(channels,[0]);self.assertTrue(physical)
            arr=np.sin(np.arange(sampfrom,sampto)/10)[:,None]
            return types.SimpleNamespace(fs=250,sig_name=["ECG1"],units=["mV"],p_signal=arr)
        mock=types.SimpleNamespace(rdheader=lambda *a,**k:h,rdann=lambda *args,**kwargs:a,rdrecord=read)
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/"dataset"
            m=prepare_dataset(CONFIG,target,mock,lambda a,b:np.arange(0,len(a),250))
            self.assertEqual(m["status"],"complete")
            x,rr,y,idx,m=load_dataset(CONFIG,target)
            self.assertEqual(x.shape,(80,7500));self.assertEqual(rr.shape,(80,9))
            self.assertEqual(len(calls),40);self.assertEqual(len(idx["train"]),48)
            with (target/"signals.npz").open("ab") as f:f.write(b"tampering")
            with self.assertRaises(ValueError):load_dataset(CONFIG,target)

    def test_torch_heads(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from ecg_core.models.rhythm import RhythmNet
        model=RhythmNet();x=torch.rand(2,1,7500);rr=torch.rand(2,9)
        raw,fusion=model(x,rr)
        self.assertEqual(raw.shape,(2,2));self.assertEqual(fusion.shape,(2,2))
        self.assertTrue(torch.allclose(raw,model(x,rr+1)[0]))
        (raw.square().mean()+fusion.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


    def test_torch_pipeline_and_resume(self):
        try:
            import torch
            import wfdb
        except ImportError:
            self.skipTest("PyTorch or WFDB unavailable")
        from unittest.mock import patch
        from ecg_core.training import rhythm as training
        cfg=json.loads(json.dumps(CONFIG))
        cfg["training"].update(epochs=2,batch_size=16)
        h=types.SimpleNamespace(fs=250,n_sig=2,sig_len=15000,sig_name=["ECG1","ECG2"],units=["mV","mV"])
        a=types.SimpleNamespace(sample=np.array([0,7500]),symbol=["+","+"],aux_note=["(N","(AFIB"])
        def read(rid,pn_dir,sampfrom,sampto,channels,physical):
            arr=np.sin(np.arange(sampfrom,sampto)/10)[:,None]
            return types.SimpleNamespace(fs=250,sig_name=["ECG1"],units=["mV"],p_signal=arr)
        mock=types.SimpleNamespace(rdheader=lambda *a,**k:h,rdann=lambda *args,**kwargs:a,rdrecord=read)
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp); dataset=root/"dataset";run=root/"run"
                prepare_dataset(cfg,dataset,mock,lambda a,b:np.arange(0,len(a),250))
                original=training.atomic_save
                def interrupted(torch_module,payload,path):
                    original(torch_module,payload,path)
                    if path.name=="last.pt" and payload["epoch"]==1:
                        raise RuntimeError("synthetic interruption")
                with patch.object(training,"revision",return_value="synthetic-test"):
                    with patch.object(training,"atomic_save",side_effect=interrupted):
                        with self.assertRaisesRegex(RuntimeError,"synthetic interruption"):
                            training.train(cfg,dataset,run,"cpu")
                    result=training.train(cfg,dataset,run,"cpu",resume=True)
                self.assertEqual(result["status"],"complete")
                self.assertEqual(set(result["reports"]["test"]),{"rr_logistic","waveform","fusion"})
                self.assertEqual(len(json.loads((run/"history.json").read_text())),2)
                self.assertTrue((run/"best_waveform.pt").is_file())
                self.assertTrue((run/"best_fusion.pt").is_file())
        finally:
            torch.set_num_threads(old_threads)
